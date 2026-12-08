import unittest

from desktop_arm import ros_config, scene


class RosConfigTests(unittest.TestCase):
    def test_controllers_drive_the_arm_and_the_left_jaw(self):
        config = ros_config.controllers()
        arm = config[ros_config.ARM_CONTROLLER]["ros__parameters"]
        jaw = config[ros_config.GRIPPER_CONTROLLER]["ros__parameters"]
        self.assertEqual(arm["joints"], list(scene.ARM_JOINTS))
        self.assertEqual(jaw["joints"], [scene.JAW_JOINTS[0]])

    @unittest.skipUnless(ros_config.URDF.exists(), "run python -m desktop_arm.robot_description")
    def test_moveit_executes_through_the_arm_controller(self):
        config = ros_config.moveit()
        manager = config["moveit_simple_controller_manager"]
        self.assertEqual(manager["controller_names"], [ros_config.ARM_CONTROLLER])
        self.assertIn("<ros2_control", config["robot_description"])

    @unittest.skipUnless(ros_config.URDF.exists(), "run python -m desktop_arm.robot_description")
    def test_every_moveit_node_starts_on_simulation_time(self):
        params = ros_config.moveit_params()
        self.assertEqual(params["/**"]["ros__parameters"], {"use_sim_time": True})
        self.assertEqual(params[ros_config.MOVEIT_NODE]["ros__parameters"], ros_config.moveit())


if __name__ == "__main__":
    unittest.main()
