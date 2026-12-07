"""The MoveIt URDF puts the grasp point and camera where the MuJoCo model does."""

import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from desktop_arm import paraflex, robot_description, scene


def _transform(origin: ET.Element) -> np.ndarray:
    """4x4 transform of a URDF <origin> (fixed-axis roll, pitch, yaw)."""
    roll, pitch, yaw = map(float, origin.get("rpy").split())
    cr, sr, cp, sp, cy, sy = (np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch),
                              np.cos(yaw), np.sin(yaw))
    out = np.eye(4)
    out[:3, :3] = (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
                   @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
                   @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))
    out[:3, 3] = list(map(float, origin.get("xyz").split()))
    return out


def _forward(robot: ET.Element, link: str, angles: dict[str, float]) -> np.ndarray:
    """Pose of `link` in the root link's frame, from the URDF alone."""
    joints = {j.find("child").get("link"): j for j in robot.findall("joint")}
    pose = np.eye(4)
    while link in joints:
        joint = joints[link]
        step = _transform(joint.find("origin"))
        if joint.get("type") == "revolute":
            axis = np.array(list(map(float, joint.find("axis").get("xyz").split())))
            rotation = np.zeros(9)
            quat = np.zeros(4)
            mujoco.mju_axisAngle2Quat(quat, axis, angles.get(joint.get("name"), 0.0))
            mujoco.mju_quat2Mat(rotation, quat)
            turn = np.eye(4)
            turn[:3, :3] = rotation.reshape(3, 3)
            step = step @ turn
        pose = step @ pose
        link = joint.find("parent").get("link")
    return pose


@unittest.skipUnless(paraflex.MODEL.exists(), "ParaFlex MJCF not fetched")
class RobotDescriptionTests(unittest.TestCase):
    """Generated description matches the MJCF it came from."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        out = Path(cls.folder.name)
        robot_description.write(out)
        cls.robot = ET.parse(out / "so101_paraflex.urdf").getroot()
        cls.srdf = ET.parse(out / "so101_paraflex.srdf").getroot()
        cls.meshes = sorted((out / "meshes").iterdir())

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_grasp_point_and_camera_match_mujoco_at_random_poses(self):
        model = scene.installed()[0].compile()  # the world MuJoCo simulates for ROS
        data = mujoco.MjData(model)
        rng = np.random.default_rng(1)
        for _ in range(20):
            angles = {name: rng.uniform(*model.joint(name).range) for name in scene.ARM_JOINTS}
            for name, value in angles.items():
                data.joint(name).qpos = value
            mujoco.mj_kinematics(model, data)
            mujoco.mj_camlight(model, data)
            tcp = _forward(self.robot, "tcp", angles)
            site = data.site(paraflex.SITE)
            self.assertLess(np.linalg.norm(tcp[:3, 3] - site.xpos), 1e-6)
            np.testing.assert_allclose(tcp[:3, :3], site.xmat.reshape(3, 3), atol=1e-6)
            camera = _forward(self.robot, "wrist_cam_optical", angles)
            np.testing.assert_allclose(camera[:3, 3], data.cam("wrist_cam").xpos, atol=1e-6)
            # Optical frame looks along +z: MuJoCo's camera looks along its -z.
            np.testing.assert_allclose(camera[:3, 2], -data.cam("wrist_cam").xmat.reshape(3, 3)
                                       [:, 2], atol=1e-6)

    def test_ros2_control_commands_arm_and_left_jaw_only(self):
        control = self.robot.find("ros2_control")
        commanded = [j.get("name") for j in control.iter("joint")
                     if j.find("command_interface") is not None]
        self.assertEqual(commanded, [*scene.ARM_JOINTS, "paraflex_left_jaw"])
        self.assertEqual(control.find("sensor").get("name"), scene.CAMERA)

    def test_every_mesh_is_written_and_referenced(self):
        used = {m.get("filename") for m in self.robot.iter("mesh")}
        self.assertEqual(used, {f"file://{p.resolve()}" for p in self.meshes})

    def test_arm_links_that_can_meet_are_still_checked(self):
        skipped = {frozenset((d.get("link1"), d.get("link2")))
                   for d in self.srdf.iter("disable_collisions")}
        self.assertNotIn(frozenset(("shoulder", "gripper")), skipped)


if __name__ == "__main__":
    unittest.main()
