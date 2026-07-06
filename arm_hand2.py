#!/usr/bin/env python3

import threading

import mujoco
import mujoco.viewer
from loop_rate_limiters import RateLimiter

import mink

import rclpy
from rclpy.node import Node
from r1_msgs.msg import R1GloveState, R1ForceCommands

from arm_hand import (
    FORCE_CMD_FINGERS,
    FORCE_COMMAND_TOPIC,
    IIWA_HOME_QPOS,
    PREFIX,
    build_geom_to_finger_map,
    clamp,
    construct_model,
    forces_to_r1_command,
    hold_position_actuators_at_current_qpos,
    move_target_with_arrow_key,
    read_finger_contact_forces_n,
    set_initial_downward_target,
)


GLOVE_STATE_TOPIC = "/r1/glove53/lh/glove_states"
FINGER_ORDER = ["thumb", "index", "middle", "ring", "pinky"]

# R1GloveState.normalized_finger_positions:
# [flex_thumb..flex_pinky, abd_thumb..abd_pinky], each nominally 0..10000.
GLOVE_NORM_MAX = 10000.0

# Low-pass the commanded hand pose to avoid snapping when glove data jitters.
ANGLE_LOWPASS_ALPHA = 0.35

# Bend values below this are treated as open hand. This helps avoid tiny
# positive normalized values making the simulated fingers look half tense.
FLEX_DEADBAND = 0.03


def lerp(x, lo, hi):
    return lo + x * (hi - lo)


def normalize_bend(value):
    x = clamp(float(value) / GLOVE_NORM_MAX, 0.0, 1.0)
    if x < FLEX_DEADBAND:
        return 0.0

    return (x - FLEX_DEADBAND) / (1.0 - FLEX_DEADBAND)


def actuator_id(model, actuator_name):
    full_name = f"{PREFIX}{actuator_name}"
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, full_name)
    if aid < 0:
        raise RuntimeError(f"Actuator not found: {full_name}")

    return aid


def set_actuator_target(model, data, aid, value):
    if model.actuator_ctrllimited[aid]:
        lo, hi = model.actuator_ctrlrange[aid]
        value = clamp(float(value), float(lo), float(hi))

    data.ctrl[aid] = value


def zero_hand_joint_velocity(model, vel):
    for joint_id in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        if name is None or not name.startswith(PREFIX):
            continue

        dof_adr = model.jnt_dofadr[joint_id]
        dof_num = 1

        if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_BALL:
            dof_num = 3
        elif model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
            dof_num = 6

        vel[dof_adr:dof_adr + dof_num] = 0.0


class SenseGloveAngleReceiver(Node):
    """Receives SenseGlove bend values and maps them to SharpaWave joints."""

    def __init__(self, model):
        super().__init__("senseglove_angle_receiver")

        self.model = model
        self.lock = threading.Lock()
        self.targets = {}
        self.have_glove_data = False

        self.act = {
            name: actuator_id(model, name)
            for name in [
                "left_thumb_CMC_FE",
                "left_thumb_CMC_AA",
                "left_thumb_MCP_FE",
                "left_thumb_MCP_AA",
                "left_thumb_IP",
                "left_index_MCP_FE",
                "left_index_MCP_AA",
                "left_index_PIP",
                "left_index_DIP",
                "left_middle_MCP_FE",
                "left_middle_MCP_AA",
                "left_middle_PIP",
                "left_middle_DIP",
                "left_ring_MCP_FE",
                "left_ring_MCP_AA",
                "left_ring_PIP",
                "left_ring_DIP",
                "left_pinky_CMC",
                "left_pinky_MCP_FE",
                "left_pinky_MCP_AA",
                "left_pinky_PIP",
                "left_pinky_DIP",
            ]
        }

        self.sub = self.create_subscription(
            R1GloveState,
            GLOVE_STATE_TOPIC,
            self.glove_callback,
            10,
        )

        self.force_pub = self.create_publisher(
            R1ForceCommands,
            FORCE_COMMAND_TOPIC,
            10,
        )

        self.get_logger().info(f"Listening to {GLOVE_STATE_TOPIC}")

    def blend_target(self, name, value):
        old = self.targets.get(name, value)
        self.targets[name] = (
            (1.0 - ANGLE_LOWPASS_ALPHA) * old
            + ANGLE_LOWPASS_ALPHA * value
        )

    def blend_to_actuator_range(self, name, ratio, open_value=0.0):
        aid = self.act[name]
        lo, hi = self.model.actuator_ctrlrange[aid]

        open_value = clamp(open_value, float(lo), float(hi))
        closed_value = float(hi)
        self.blend_target(name, lerp(ratio, open_value, closed_value))

    def set_finger_targets(self, finger, flex, abduction):
        abduction_centered = (abduction - 0.5) * 2.0

        if finger == "thumb":
            self.blend_to_actuator_range("left_thumb_CMC_FE", flex)
            self.blend_target("left_thumb_CMC_AA", lerp(abduction, -0.25, 0.25))
            self.blend_to_actuator_range("left_thumb_MCP_FE", flex)
            self.blend_target("left_thumb_MCP_AA", 0.0)
            self.blend_to_actuator_range("left_thumb_IP", flex)
            return

        prefix = f"left_{finger}"

        # Sign convention copied from the old MuJoCo glove bridge: index/middle
        # abduct opposite from ring/pinky for a natural spread/close motion.
        aa = -1.0 * abduction_centered * 0.25

        self.blend_to_actuator_range(f"{prefix}_MCP_FE", flex)
        self.blend_target(f"{prefix}_MCP_AA", aa)
        self.blend_to_actuator_range(f"{prefix}_PIP", flex)
        self.blend_to_actuator_range(f"{prefix}_DIP", flex)

        if finger == "pinky":
            self.blend_to_actuator_range("left_pinky_CMC", flex)

    def glove_callback(self, msg):
        values = list(msg.normalized_finger_positions)
        if len(values) < 10:
            self.get_logger().warn(
                "normalized_finger_positions needs 10 values: "
                "[5 flexions, 5 abductions]"
            )
            return

        flexions = [normalize_bend(v) for v in values[:5]]
        abductions = [
            clamp(float(v) / GLOVE_NORM_MAX, 0.0, 1.0)
            for v in values[5:10]
        ]

        with self.lock:
            for i, finger in enumerate(FINGER_ORDER):
                self.set_finger_targets(finger, flexions[i], abductions[i])

            self.have_glove_data = True

    def apply_targets(self, data):
        with self.lock:
            for name, value in self.targets.items():
                set_actuator_target(self.model, data, self.act[name], value)

    def publish_force_commands(self, force_values_mn):
        msg = R1ForceCommands()
        msg.force_values = [int(v) for v in force_values_mn]
        self.force_pub.publish(msg)


def main():
    rclpy.init()

    model = construct_model()
    glove_node = SenseGloveAngleReceiver(model)

    ros_thread = threading.Thread(
        target=rclpy.spin,
        args=(glove_node,),
        daemon=True,
    )
    ros_thread.start()

    configuration = mink.Configuration(model)
    data = configuration.data

    geom_to_finger = build_geom_to_finger_map(model)
    filtered_force_cmd = {finger: 0.0 for finger in FORCE_CMD_FINGERS}
    loop_count = 0

    end_effector_task = mink.FrameTask(
        frame_name="attachment_site",
        frame_type="site",
        position_cost=1.0,
        orientation_cost=1.0,
        lm_damping=1.0,
    )

    posture_task = mink.PostureTask(model=model, cost=5e-2)

    tasks = [end_effector_task, posture_task]

    limits = [
        mink.ConfigurationLimit(model=model),
    ]

    solver = "daqp"

    try:
        def key_callback(key):
            move_target_with_arrow_key(model, data, key)

        with mujoco.viewer.launch_passive(
            model=model,
            data=data,
            key_callback=key_callback,
            show_left_ui=True,
            show_right_ui=True,
        ) as viewer:
            mujoco.mjv_defaultFreeCamera(model, viewer.cam)

            mujoco.mj_resetData(model, data)
            data.qpos[:7] = IIWA_HOME_QPOS
            hold_position_actuators_at_current_qpos(model, data)

            configuration.update(data.qpos)
            posture_task.set_target_from_configuration(configuration)

            mink.move_mocap_to_frame(model, data, "target", "attachment_site", "site")
            set_initial_downward_target(model, data)

            rate = RateLimiter(frequency=100.0, warn=False)

            print("Running SenseGlove angle-based retargeting.")
            print("Using normalized_finger_positions: 5 flexions + 5 abductions.")

            while viewer.is_running() and rclpy.ok():
                configuration.update(data.qpos)

                T_wt = mink.SE3.from_mocap_name(model, data, "target")
                end_effector_task.set_target(T_wt)

                vel = mink.solve_ik(
                    configuration,
                    tasks,
                    rate.dt,
                    solver,
                    damping=1e-3,
                    limits=limits,
                )
                zero_hand_joint_velocity(model, vel)

                configuration.integrate_inplace(vel, rate.dt)

                hold_position_actuators_at_current_qpos(model, data)
                glove_node.apply_targets(data)

                mujoco.mj_step(model, data)

                contact_forces_n = read_finger_contact_forces_n(
                    model,
                    data,
                    geom_to_finger,
                )

                loop_count += 1

                if loop_count % 2 == 0:
                    force_cmd_mn = forces_to_r1_command(
                        contact_forces_n,
                        filtered_force_cmd,
                    )

                    glove_node.publish_force_commands(force_cmd_mn)

                mujoco.mj_camlight(model, data)
                viewer.sync()
                rate.sleep()

    finally:
        glove_node.destroy_node()
        rclpy.shutdown()
        ros_thread.join(timeout=1.0)


if __name__ == "__main__":
    main()
