#!/usr/bin/env python3

from pathlib import Path
import threading
import time

import numpy as np

import mujoco
import mujoco.viewer
from loop_rate_limiters import RateLimiter

import mink

import rclpy
from rclpy.node import Node
from r1_msgs.msg import R1GloveState, R1ForceCommands


_HERE = Path(__file__).parent
_ARM_XML = _HERE / "scene.xml"
_HAND_XML = _HERE / "sharpa_wave" / "left_hand.xml"

PREFIX = "sharpa_left/"
HAND_ROOT = "left_hand_C_MC"
PALM_SITE="wrist_site"
PALM_NAME = f"{PREFIX}{PALM_SITE}"
PALM_FRAME_TYPE="site"

# These are SharpaWave fingertip site names.
# Your XML has these sites: left_thumb_fingertip, left_index_fingertip,
# left_middle_fingertip, left_ring_fingertip, left_pinky_fingertip.
fingers = [
    "left_ring_fingertip",
    "left_middle_fingertip",
    "left_index_fingertip",
    "left_thumb_fingertip",
    "left_pinky_fingertip",
]

FINGER_TO_GLOVE = {
    "left_thumb_fingertip": "thumb",
    "left_index_fingertip": "index",
    "left_middle_fingertip": "middle",
    "left_ring_fingertip": "ring",
    "left_pinky_fingertip": "pinky",
}

# R1 force command order.
# Start with thumb, index, middle, ring.
# Pinky is not included for now.
FORCE_CMD_FINGERS = ["thumb", "index", "middle", "ring"]

# Check this with:
# ros2 topic list | grep force
FORCE_COMMAND_TOPIC = "/r1/glove53/lh/force_commands"

# Safety/tuning constants.
# R1ForceCommands.force_values is int32[].
# Treat these as mN-like command values.
MAX_FORCE_CMD_MN = 2000
NEWTON_TO_COMMAND_MN = 20000.0
FORCE_LOWPASS_ALPHA = 0.25
PUBLISH_FORCE_EVERY_N_LOOPS = 2

FINGER_ROOT_BODIES = {
    "thumb": f"{PREFIX}left_thumb_CMC_VL",
    "index": f"{PREFIX}left_index_MCP_VL",
    "middle": f"{PREFIX}left_middle_MCP_VL",
    "ring": f"{PREFIX}left_ring_MCP_VL",
    "pinky": f"{PREFIX}left_pinky_MC",
}

INITIAL_OBJECT_BODIES = ("generated_object", "soft_cube", "predicted_object")

# Desired wrist axes in world coordinates. The hand model's local +X axis is the
# palm-normal direction, so make it point down initially. Local +Z points the
# opposite way from the previous startup pose.
INITIAL_WRIST_ROT_WORLD = np.array(
    [
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
    ],
    dtype=float,
)
INITIAL_WRIST_OFFSET_FROM_BOX = np.array([0.0, 0.0, 0.14], dtype=float)

ARROW_MOVE_STEP_M = 0.01
KEY_RIGHT = 262
KEY_LEFT = 263
KEY_DOWN = 264
KEY_UP = 265
KEY_W = 87
KEY_S = 83

# Only the KUKA arm home qpos.
# Do not use the old Allegro hand qpos for SharpaWave.
IIWA_HOME_QPOS = np.array(
    [-0.0759329, 0.153982, 0.104381, -1.8971, 0.245996, 0.34972, -0.239115],
    dtype=float,
)


def clamp(x, lo, hi):
    return max(lo, min(x, hi))


def construct_model() -> mujoco.MjModel:
    arm = mujoco.MjSpec.from_file(_ARM_XML.as_posix())
    hand = mujoco.MjSpec.from_file(_HAND_XML.as_posix())

    site = arm.site("attachment_site")
    arm.attach(hand, prefix=PREFIX, site=site)

    for finger in fingers:
        body = arm.worldbody.add_body(name=f"{finger}_target", mocap=True)
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=(0.005,) * 3,
            contype=0,
            conaffinity=0,
            rgba=(0.6, 0.3, 0.3, 0.5),
        )

    return arm.compile()


class SenseGloveTipReceiver(Node):
    """
    Receives real SenseGlove fingertip positions.

    We only use msg.finger_tip_positions.
    We do not use joint angles or normalized_finger_positions here.
    """

    def __init__(self):
        super().__init__("senseglove_tip_receiver")

        self.lock = threading.Lock()

        self.tip_pos = {
            "thumb": None,
            "index": None,
            "middle": None,
            "ring": None,
            "pinky": None,
        }

        self.sub = self.create_subscription(
            R1GloveState,
            "/r1/glove53/lh/glove_states",
            self.glove_callback,
            10,
        )

        self.force_pub = self.create_publisher(
            R1ForceCommands,
            "/r1/glove53/lh/force_commands",
            10,
        )

        self.get_logger().info("Listening to /r1/glove53/lh/glove_states")

    def glove_callback(self, msg):
        positions = list(msg.finger_tip_positions)

        # Usually the order is thumb, index, middle, ring, little/pinky.
        fallback_order = ["thumb", "index", "middle", "ring", "pinky"]

        with self.lock:
            for i, p in enumerate(positions):
                if i >= 5:
                    break

                finger = None

                # Prefer finger_names if available.
                if i < len(msg.finger_names):
                    raw_name = msg.finger_names[i].lower()

                    if "thumb" in raw_name:
                        finger = "thumb"
                    elif "index" in raw_name:
                        finger = "index"
                    elif "middle" in raw_name:
                        finger = "middle"
                    elif "ring" in raw_name:
                        finger = "ring"
                    elif "little" in raw_name or "pinky" in raw_name:
                        finger = "pinky"

                # Fallback if finger_names is empty or strange.
                if finger is None:
                    finger = fallback_order[i]

                self.tip_pos[finger] = np.array([p.x, p.y, p.z], dtype=float)

    def get_tip_positions(self):
        with self.lock:
            return {
                k: None if v is None else v.copy()
                for k, v in self.tip_pos.items()
            }
    
    def publish_force_commands(self, force_values_mn):
        msg = R1ForceCommands()
        msg.force_values = [int(v) for v in force_values_mn]
        self.force_pub.publish(msg)


def set_mocap_pos(model, data, body_name, pos_world):
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise RuntimeError(f"Mocap body not found: {body_name}")

    mocap_id = model.body_mocapid[body_id]
    if mocap_id < 0:
        raise RuntimeError(f"Body is not mocap: {body_name}")

    data.mocap_pos[mocap_id] = pos_world


def get_mocap_id(model, body_name):
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise RuntimeError(f"Mocap body not found: {body_name}")

    mocap_id = model.body_mocapid[body_id]
    if mocap_id < 0:
        raise RuntimeError(f"Body is not mocap: {body_name}")

    return mocap_id


def set_mocap_pose(model, data, body_name, pos_world, quat_wxyz):
    mocap_id = get_mocap_id(model, body_name)
    data.mocap_pos[mocap_id] = pos_world
    data.mocap_quat[mocap_id] = quat_wxyz


def move_target_with_arrow_key(model, data, key):
    key_to_wrist_delta = {
        KEY_UP: np.array([-3.0, 0.0, 0.0], dtype=float),
        KEY_DOWN: np.array([3.0, 0.0, 0.0], dtype=float),
        KEY_LEFT: np.array([0.0, 3.0, 0.0], dtype=float),
        KEY_RIGHT: np.array([0.0, -3.0, 0.0], dtype=float),
        KEY_W: np.array([0.0, 0.0, 3.0], dtype=float),
        KEY_S: np.array([0.0, 0.0, -3.0], dtype=float),
    }

    delta_wrist = key_to_wrist_delta.get(key)
    if delta_wrist is None:
        return

    attachment_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_SITE,
        "attachment_site",
    )
    wrist_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, PALM_NAME)
    if attachment_id < 0:
        raise RuntimeError("Site not found: attachment_site")
    if wrist_id < 0:
        raise RuntimeError(f"Site not found: {PALM_NAME}")

    mocap_id = get_mocap_id(model, "target")
    R_world_attachment = data.site_xmat[attachment_id].reshape(3, 3)
    R_world_wrist_actual = data.site_xmat[wrist_id].reshape(3, 3)
    R_attachment_wrist = R_world_attachment.T @ R_world_wrist_actual

    R_world_attachment_target = np.empty(9, dtype=float)
    mujoco.mju_quat2Mat(
        R_world_attachment_target,
        data.mocap_quat[mocap_id],
    )
    R_world_attachment_target = R_world_attachment_target.reshape(3, 3)
    R_world_wrist_target = R_world_attachment_target @ R_attachment_wrist

    data.mocap_pos[mocap_id] += (
        R_world_wrist_target @ delta_wrist
    ) * ARROW_MOVE_STEP_M


def set_initial_downward_target(model, data):
    attachment_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_SITE,
        "attachment_site",
    )
    wrist_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, PALM_NAME)
    object_id = next(
        (
            body_id
            for body_name in INITIAL_OBJECT_BODIES
            if (
                body_id := mujoco.mj_name2id(
                    model,
                    mujoco.mjtObj.mjOBJ_BODY,
                    body_name,
                )
            )
            >= 0
        ),
        -1,
    )

    if attachment_id < 0:
        raise RuntimeError("Site not found: attachment_site")
    if wrist_id < 0:
        raise RuntimeError(f"Site not found: {PALM_NAME}")
    if object_id < 0:
        names = ", ".join(INITIAL_OBJECT_BODIES)
        raise RuntimeError(f"Initial object body not found. Expected one of: {names}")

    R_world_attachment = data.site_xmat[attachment_id].reshape(3, 3)
    R_world_wrist = data.site_xmat[wrist_id].reshape(3, 3)
    p_world_attachment = data.site_xpos[attachment_id]
    p_world_wrist = data.site_xpos[wrist_id]
    p_world_object = data.xpos[object_id]

    R_attachment_wrist = R_world_attachment.T @ R_world_wrist
    p_attachment_wrist = R_world_attachment.T @ (
        p_world_wrist - p_world_attachment
    )

    R_world_attachment_target = INITIAL_WRIST_ROT_WORLD @ R_attachment_wrist.T
    p_world_wrist_target = p_world_object + INITIAL_WRIST_OFFSET_FROM_BOX
    p_world_attachment_target = (
        p_world_wrist_target
        - R_world_attachment_target @ p_attachment_wrist
    )

    quat_world_attachment_target = np.empty(4, dtype=float)
    mujoco.mju_mat2Quat(
        quat_world_attachment_target,
        R_world_attachment_target.reshape(-1),
    )

    set_mocap_pose(
        model,
        data,
        "target",
        p_world_attachment_target,
        quat_world_attachment_target,
    )


def palm_relative_to_world(configuration, p_palm):
    T_wp = configuration.get_transform_frame_to_world(PALM_NAME, PALM_FRAME_TYPE)
    return T_wp.translation() + T_wp.rotation().as_matrix() @ p_palm


def hold_position_actuators_at_current_qpos(model, data):
    """Keep MuJoCo position servos from fighting the IK-updated pose."""
    for actuator_id in range(model.nu):
        if model.actuator_trntype[actuator_id] != mujoco.mjtTrn.mjTRN_JOINT:
            continue

        joint_id = model.actuator_trnid[actuator_id, 0]
        qpos_adr = model.jnt_qposadr[joint_id]
        ctrl = float(data.qpos[qpos_adr])

        if model.actuator_ctrllimited[actuator_id]:
            lo, hi = model.actuator_ctrlrange[actuator_id]
            ctrl = clamp(ctrl, float(lo), float(hi))

        data.ctrl[actuator_id] = ctrl


def get_body_subtree_ids(model, root_body_name):
    root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root_body_name)
    if root_id < 0:
        raise RuntimeError(f"Finger root body not found: {root_body_name}")

    subtree = set()

    for body_id in range(model.nbody):
        cur = body_id

        while cur >= 0:
            if cur == root_id:
                subtree.add(body_id)
                break

            parent = model.body_parentid[cur]

            if parent == cur or parent < 0:
                break

            cur = parent

    return subtree


def build_geom_to_finger_map(model):
    finger_body_ids = {
        finger: get_body_subtree_ids(model, root_body)
        for finger, root_body in FINGER_ROOT_BODIES.items()
    }

    geom_to_finger = {}

    for geom_id in range(model.ngeom):
        body_id = model.geom_bodyid[geom_id]

        for finger, body_ids in finger_body_ids.items():
            if body_id in body_ids:
                geom_to_finger[geom_id] = finger
                break

    return geom_to_finger


def read_finger_contact_forces_n(model, data, geom_to_finger):
    forces = {
        "thumb": 0.0,
        "index": 0.0,
        "middle": 0.0,
        "ring": 0.0,
        "pinky": 0.0,
    }

    cforce = np.zeros(6, dtype=float)

    for contact_i in range(data.ncon):
        contact = data.contact[contact_i]

        g1 = int(contact.geom1)
        g2 = int(contact.geom2)

        f1 = geom_to_finger.get(g1)
        f2 = geom_to_finger.get(g2)

        # Ignore self-contact inside one finger.
        if f1 is not None and f2 is not None:
            continue

        mujoco.mj_contactForce(model, data, contact_i, cforce)

        # cforce[0] is the normal force in the contact frame.
        normal_force_n = max(0.0, float(cforce[0]))

        if f1 is not None and f2 != f1:
            forces[f1] += normal_force_n

        if f2 is not None and f1 != f2:
            forces[f2] += normal_force_n

    return forces


def forces_to_r1_command(forces_n, previous_cmd):
    cmd = []

    for finger in FORCE_CMD_FINGERS:
        raw = forces_n.get(finger, 0.0) * NEWTON_TO_COMMAND_MN
        raw = clamp(raw, 0.0, MAX_FORCE_CMD_MN)

        filtered = (
            (1.0 - FORCE_LOWPASS_ALPHA) * previous_cmd.get(finger, 0.0)
            + FORCE_LOWPASS_ALPHA * raw
        )

        previous_cmd[finger] = filtered
        cmd.append(int(round(filtered)))

    return cmd

def main():
    rclpy.init()
    glove_node = SenseGloveTipReceiver()

    ros_thread = threading.Thread(
        target=rclpy.spin,
        args=(glove_node,),
        daemon=True,
    )
    ros_thread.start()

    model = construct_model()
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

    finger_tasks = []
    for finger in fingers:
        task = mink.RelativeFrameTask(
            frame_name=f"{PREFIX}{finger}",
            frame_type="site",
            root_name=PALM_NAME,
            root_type=PALM_FRAME_TYPE,
            position_cost=20.0,
            orientation_cost=0.0,
            lm_damping=1.0,
        )
        finger_tasks.append(task)

    tasks = [end_effector_task, posture_task, *finger_tasks]

    limits = [
        mink.ConfigurationLimit(model=model),
    ]

    solver = "daqp"

    # This stores the initial open-pose fingertip positions.
    glove_open = None
    model_open = {}

    POSITION_SCALE = {
        "thumb": 0.9,
        "index": 0.9,
        "middle": 0.9,
        "ring": 0.9,
        "pinky": 0.9,
    }
    # First guess: glove coordinates match model coordinates.
    # If the hand moves in the wrong direction, change signs or swap axes here.
    R_GLOVE_TO_MODEL = np.array(
        [
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=float,
    )


    # If R1 fingertip positions are already meters, set this to 1.0.
    # If they are millimeters, keep this as 0.001.
    GLOVE_POS_TO_METERS = 0.001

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

            # Reset model.
            mujoco.mj_resetData(model, data)

            # Set KUKA home only.
            data.qpos[:7] = IIWA_HOME_QPOS
            hold_position_actuators_at_current_qpos(model, data)

            configuration.update(data.qpos)
            posture_task.set_target_from_configuration(configuration)

            # Put KUKA target at attachment site.
            mink.move_mocap_to_frame(model, data, "target", "attachment_site", "site")
            set_initial_downward_target(model, data)

            # Put fingertip targets at current SharpaWave fingertip sites.
            for finger in fingers:
                mink.move_mocap_to_frame(
                    model,
                    data,
                    f"{finger}_target",
                    f"{PREFIX}{finger}",
                    "site",
                )

            # Store model open fingertip locations in palm frame.
            for finger in fingers:
                T_pf = configuration.get_transform(
                    f"{PREFIX}{finger}",
                    "site",
                    PALM_NAME,
                    PALM_FRAME_TYPE,
                )
                model_open[finger] = T_pf.translation().copy()


            rate = RateLimiter(frequency=100.0, warn=False)

            print("Running SenseGlove fingertip-position retargeting.")
            print("Keep your hand open/neutral at startup for calibration.")

            while viewer.is_running() and rclpy.ok():
                configuration.update(data.qpos)

                # Update KUKA end-effector task.
                T_wt = mink.SE3.from_mocap_name(model, data, "target")
                end_effector_task.set_target(T_wt)

                # Read SenseGlove fingertip positions.
                tip_positions = glove_node.get_tip_positions()

                # Capture initial glove fingertip positions once.
                if glove_open is None and all(v is not None for v in tip_positions.values()):
                    glove_open = {
                        k: v.copy()
                        for k, v in tip_positions.items()
                    }

                    print("Captured glove open fingertip calibration:")
                    for k, v in glove_open.items():
                        print(k, v)

                # If calibrated, move MuJoCo fingertip targets from glove fingertip motion.
                if glove_open is not None:
                    for finger in fingers:
                        glove_name = FINGER_TO_GLOVE[finger]

                        g_now = tip_positions[glove_name]

                        if g_now is None:
                            continue

                        delta_glove = (g_now - glove_open[glove_name]) * GLOVE_POS_TO_METERS
                        delta_model = R_GLOVE_TO_MODEL @ delta_glove

                        p_target_palm = (
                            model_open[finger]
                            + POSITION_SCALE[glove_name] * delta_model
                        )

                        # Convert palm-relative target into world target.
                        p_target_world = palm_relative_to_world(
                            configuration,
                            p_target_palm,
                        )

                        set_mocap_pos(
                            model,
                            data,
                            f"{finger}_target",
                            p_target_world,
                        )

                # Update finger IK tasks from mocap targets.
                for finger, task in zip(fingers, finger_tasks):
                    T_pm = configuration.get_transform(
                        f"{finger}_target",
                        "body",
                        PALM_NAME,
                        PALM_FRAME_TYPE,
                    )
                    task.set_target(T_pm)

                # Solve IK.
                vel = mink.solve_ik(
                    configuration,
                    tasks,
                    rate.dt,
                    solver,
                    damping=1e-3,
                    limits=limits,
                )

                configuration.integrate_inplace(vel, rate.dt)

                hold_position_actuators_at_current_qpos(model, data)

                # Advance physics once so free objects and contacts update.
                mujoco.mj_step(model, data)

                contact_forces_n = read_finger_contact_forces_n(
                    model,
                    data,
                    geom_to_finger,
                )

                loop_count += 1

                if loop_count % PUBLISH_FORCE_EVERY_N_LOOPS == 0:
                    force_cmd_mn = forces_to_r1_command(
                        contact_forces_n,
                        filtered_force_cmd,
                    )

                    glove_node.publish_force_commands(force_cmd_mn)

                    # if any(v > 0 for v in force_cmd_mn):
                    #     print("force_cmd_mN", dict(zip(FORCE_CMD_FINGERS, force_cmd_mn)))
                mujoco.mj_camlight(model, data)

                viewer.sync()
                rate.sleep()

    finally:
        glove_node.destroy_node()
        rclpy.shutdown()
        ros_thread.join(timeout=1.0)


if __name__ == "__main__":
    main()
