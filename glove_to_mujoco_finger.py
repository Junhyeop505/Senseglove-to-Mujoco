#!/usr/bin/env python3

import threading
import time
import numpy as np

import mujoco
import mujoco.viewer

import rclpy
from rclpy.node import Node
from r1_msgs.msg import R1GloveState
from r1_msgs.msg import R1ForceCommands


def clamp(x, lo, hi):
    return max(lo, min(x, hi))


def lerp(x, lo, hi):
    return lo + x * (hi - lo)


class GloveToMujoco(Node):
    def __init__(self, model):
        super().__init__("glove_to_mujoco")

        self.model = model
        self.lock = threading.Lock()

        self.sub = self.create_subscription(
            R1GloveState,
            "/r1/glove53/lh/glove_states",
            self.glove_callback,
            10,
        )

        self.ffb_pub = self.create_publisher(
        R1ForceCommands,
         "/r1/glove53/lh/force_commands", 
         10)



        self.act = {}

        actuator_names = [
            "lh_A_WRJ2",
            "lh_A_WRJ1",

            "lh_A_THJ5",
            "lh_A_THJ4",
            "lh_A_THJ3",
            "lh_A_THJ2",
            "lh_A_THJ1",

            "lh_A_FFJ4",
            "lh_A_FFJ3",
            "lh_A_FFJ0",

            "lh_A_MFJ4",
            "lh_A_MFJ3",
            "lh_A_MFJ0",

            "lh_A_RFJ4",
            "lh_A_RFJ3",
            "lh_A_RFJ0",

            "lh_A_LFJ5",
            "lh_A_LFJ4",
            "lh_A_LFJ3",
            "lh_A_LFJ0",
        ]

        for name in actuator_names:
            aid = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                name,
            )

            if aid == -1:
                self.get_logger().error(f"Actuator not found: {name}")
            else:
                self.get_logger().info(f"Found actuator {name}: id={aid}")

            self.act[name] = aid

        self.targets = {name: 0.0 for name in actuator_names}

        self.get_logger().info("Glove to MuJoCo bridge started")

    def set_target(self, name, value):
        aid = self.act[name]

        if aid == -1:
            return

        lo, hi = self.model.actuator_ctrlrange[aid]
        self.targets[name] = clamp(value, lo, hi)

    def glove_callback(self, msg):
        # Use this temporarily to confirm that glove data is arriving.
        # self.get_logger().info(
        #     f"raw glove: {list(msg.normalized_finger_positions)}"
        # )

        thumb = clamp(msg.normalized_finger_positions[0] / 10000.0, 0.0, 1.0)
        index = clamp(msg.normalized_finger_positions[1] / 10000.0, 0.0, 1.0)
        middle = clamp(msg.normalized_finger_positions[2] / 10000.0, 0.0, 1.0)
        ring = clamp(msg.normalized_finger_positions[3] / 10000.0, 0.0, 1.0)
        little = clamp(msg.normalized_finger_positions[4] / 10000.0, 0.0, 1.0)
        thumb_a=msg.normalized_finger_positions[5] / 10000.0
        index_a=0.349/2.0-(((msg.normalized_finger_positions[6] / 10000.0))*(0.349))
        middle_a=0.349/2.0-(((msg.normalized_finger_positions[7] / 10000.0))*(0.349))
        ring_a=(((msg.normalized_finger_positions[8] / 10000.0))*(0.349))-0.349/2.0
        little_a=(((msg.normalized_finger_positions[9] / 10000.0))*(0.349))-0.349/2.0

        with self.lock:
            self.set_target("lh_A_THJ5", lerp(thumb, -0.2, 0.8))
            self.set_target("lh_A_THJ4", thumb_a)
            self.set_target("lh_A_THJ3", 0.0)
            self.set_target("lh_A_THJ2", lerp(thumb, 0.0, 0.6))
            self.set_target("lh_A_THJ1", lerp(thumb, 0.0, 1.0))

            # Index finger
            self.set_target("lh_A_FFJ4", index_a)
            self.set_target("lh_A_FFJ3", lerp(index, 0.0, 1.3))
            self.set_target("lh_A_FFJ0", lerp(index, 0.0, 3.14))

            # Middle finger
            self.set_target("lh_A_MFJ4", middle_a)
            self.set_target("lh_A_MFJ3", lerp(middle, 0.0, 1.3))
            self.set_target("lh_A_MFJ0", lerp(middle, 0.0, 3.14))

            # Ring finger
            self.set_target("lh_A_RFJ4", ring_a)
            self.set_target("lh_A_RFJ3", lerp(ring, 0.0, 1.3))
            self.set_target("lh_A_RFJ0", lerp(ring, 0.0, 3.14))

            # Little finger
            self.set_target("lh_A_LFJ5", 0.0)
            self.set_target("lh_A_LFJ4", little_a)
            self.set_target("lh_A_LFJ3", lerp(little, 0.0, 1.3))
            self.set_target("lh_A_LFJ0", lerp(little, 0.0, 3.14))

    def apply_targets(self, data):
        with self.lock:
            for name, value in self.targets.items():
                aid = self.act[name]
                if aid != -1:
                    data.ctrl[aid] = value
    
    def calculate_and_publish_haptics(self, data, max_force=20.0):
        target_bodies=[
            "lh_ffdistal",
            "lh_mfdistal",
            "lh_rfdistal",
            "lh_lfdistal",
        ]

        forces_newtons=[0.0]*4

        for i in range(data.ncon):
            contact = data.contact[i]
            body1_id = self.model.geom_bodyid[contact.geom1]
            body2_id = self.model.geom_bodyid[contact.geom2]

            body1_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body1_id)
            body2_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body2_id)

            for finger_idx, target_name in enumerate(target_bodies):
                if body1_name == target_name or body2_name == target_name:
                    c_array=np.zeros(6, dtype=np.float64)
                    mujoco.mj_contactForce(self.model, data, i, c_array)
                    normal_force = abs(c_array[0])  # Normal force component
                    forces_newtons[finger_idx] += normal_force # Normal force component

            ffb_commands=[]
            for f in forces_newtons:
                f_clamped=max(0.0, min(f, max_force))
                brake_level=int((f_clamped/max_force)*100)
                ffb_commands.append(brake_level)
            msg=R1ForceCommands()
            msg.force_values=ffb_commands
            self.ffb_pub.publish(msg)
            self.get_logger().info(
                f"forces:{forces_newtons}, ffb_commands: {ffb_commands}"
            )


def ros_spin_thread(node):
    try:
        rclpy.spin(node)
    except rclpy.executors.ExternalShutdownException:
        pass
    except Exception as e:
        print(f"ROS spin thread stopped: {e}")


def main():
    rclpy.init()

    model_path = "/home/jun/mujoco_menagerie/shadow_hand/scene_left.xml"

    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)

    node= GloveToMujoco(model)

    thread = threading.Thread(target=ros_spin_thread, args=(node,), daemon=True)
    thread.start()

    # print("Available actuators:")
    # for i in range(model.nu):
    #     print(i, mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i))


    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running() and rclpy.ok():
                node.apply_targets(data)

                mujoco.mj_step(model, data)
                node.calculate_and_publish_haptics(data)
                viewer.sync()

                time.sleep(model.opt.timestep)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()
        thread.join(timeout=1.0)


if __name__ == "__main__":
    main()