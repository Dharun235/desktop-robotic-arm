"""ROS 2 node running the MuJoCo tabletop arm: language pick-place action, state, camera.

Interfaces (all names relative to the node namespace):
- action `pick_place` (desktop_arm_interfaces/PickPlace): typed command in, stage feedback,
  measured result out. One goal at a time; a second goal while busy is rejected.
- service `list_objects` (desktop_arm_interfaces/ListObjects): what the wrist camera sees
  from the survey pose (moves the arm there); the last view while busy or holding.
- topic `joint_states` (sensor_msgs/JointState): arm joints (rad) and jaw slide (m).
- topic `wrist/image_raw` (sensor_msgs/Image, rgb8): wrist camera, the robot's only camera.

Parameters: `realtime` (pace physics to the wall clock, default true), `joint_state_hz`
(default 25), `image_hz` (default 2). The language model (`desktop_arm.language`) loads
when the node starts.
"""

import threading
from time import monotonic, sleep

import mujoco
import rclpy
from desktop_arm_interfaces.action import PickPlace
from desktop_arm_interfaces.msg import DetectedObject
from desktop_arm_interfaces.srv import ListObjects
from geometry_msgs.msg import Point
from rclpy.action import ActionServer, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState

from desktop_arm import paraflex
from desktop_arm.language import TaskReader
from desktop_arm.localize import Object3D
from desktop_arm.sim import SO101_JOINTS
from desktop_arm.tabletop import TabletopSim


def to_msg(obj: Object3D) -> DetectedObject:
    """Object3D -> DetectedObject message."""
    return DetectedObject(label=obj.label, kind=obj.kind,
                          top_center=Point(x=obj.x, y=obj.y, z=obj.top),
                          width=obj.width, length=obj.length, height=obj.height, yaw=obj.yaw)


class SimNode(Node):
    """Owns one `TabletopSim`; physics only steps while a goal executes."""

    def __init__(self):
        super().__init__("desktop_arm_sim")
        self.realtime = self.declare_parameter("realtime", True).value
        self.joint_period = 1.0 / self.declare_parameter("joint_state_hz", 25.0).value
        self.image_period = 1.0 / self.declare_parameter("image_hz", 2.0).value
        self.joint_pub = self.create_publisher(JointState, "joint_states", 10)
        self.image_pub = self.create_publisher(Image, "wrist/image_raw", 2)
        self.lock = threading.Lock()  # held while a goal steps the simulation
        self.sim = TabletopSim(reader=TaskReader())
        self.renderer = mujoco.Renderer(self.sim.model, 240, 320)
        jaw = _gripper_joint(self.sim.model)
        self.joint_names = [*SO101_JOINTS, jaw]
        self.grip_qpos = int(self.sim.model.joint(jaw).qposadr[0])
        self._last_joint = self._last_image = self._wall_start = self._sim_start = 0.0
        self.sim.arm.on_step = self._on_step  # after the scene settled and state exists
        idle = MutuallyExclusiveCallbackGroup()
        self.action = ActionServer(self, PickPlace, "pick_place", self._execute,
                     goal_callback=self._accept, callback_group=ReentrantCallbackGroup())
        self.create_service(ListObjects, "list_objects", self._list, callback_group=idle)
        self.create_timer(self.joint_period, self._idle_publish, callback_group=idle)
        self.get_logger().info("ready: send a goal to 'pick_place' or run `say \"...\"`")

    def _accept(self, goal: PickPlace.Goal) -> GoalResponse:
        """Reject a goal while another is executing."""
        if self.lock.locked():
            self.get_logger().warning(f"busy, rejected: {goal.command!r}")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _execute(self, goal_handle) -> PickPlace.Result:
        """Plan and run one command, streaming stages as feedback."""
        command = goal_handle.request.command
        result = PickPlace.Result()

        def stage(name: str) -> None:
            goal_handle.publish_feedback(PickPlace.Feedback(stage=name))

        with self.lock:
            self.sim.on_stage = stage
            self._wall_start, self._sim_start = monotonic(), self.sim.data.time
            try:
                outcome = self.sim.command(command)
            except (ValueError, OSError) as error:
                result.message = str(error)
                self.get_logger().warning(f"cannot {command!r}: {error}")
                goal_handle.abort()
                return result
        result.success, result.error_mm = outcome.success, outcome.error_mm
        result.summary = outcome.summary
        result.message = (f"grasped={outcome.grasped} lifted={outcome.lifted} "
                          f"upright={outcome.upright} others moved {outcome.disturbed_mm} mm "
                          f"attempts={outcome.attempts} " + "; ".join(outcome.notes))
        self.get_logger().info(f"{'PASS' if outcome.success else 'FAIL'} {outcome.summary}")
        if outcome.success:
            goal_handle.succeed()
        else:
            goal_handle.abort()
        self._publish_image()
        return result

    def _list(self, request, response):
        """Fill the service response with current (or last, when busy) detections."""
        if self.sim.held is None and self.lock.acquire(blocking=False):
            try:
                self.sim.survey()
                seen = self.sim.look([])  # unnamed: objects are named by commands
            finally:
                self.lock.release()
        else:
            seen = self.sim.seen
        response.objects = [to_msg(d) for d in seen]
        return response

    def _on_step(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Physics-step hook: publish at the configured sim-time rates, pace to wall clock."""
        if data.time - self._last_joint >= self.joint_period:
            self._last_joint = data.time
            self._publish_joints()
            if self.realtime:
                lag = (data.time - self._sim_start) - (monotonic() - self._wall_start)
                if lag > 0:
                    sleep(lag)
        if data.time - self._last_image >= self.image_period:
            self._last_image = data.time
            self._publish_image()

    def _idle_publish(self) -> None:
        """Keep joint states flowing while no goal is running."""
        if not self.lock.locked():
            self._publish_joints()

    def _publish_joints(self) -> None:
        data = self.sim.data
        msg = JointState(name=self.joint_names)
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.position = [*map(float, self.sim.arm.arm_q), float(data.qpos[self.grip_qpos])]
        self.joint_pub.publish(msg)

    def _publish_image(self) -> None:
        self.renderer.update_scene(self.sim.data, camera="wrist_cam")
        rgb = self.renderer.render()
        msg = Image(height=rgb.shape[0], width=rgb.shape[1], encoding="rgb8",
                    step=3 * rgb.shape[1], data=rgb.tobytes())
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "wrist_camera"
        self.image_pub.publish(msg)


def _gripper_joint(model: mujoco.MjModel) -> str:
    """Name of the joint the ParaFlex gripper actuator drives."""
    return model.joint(int(model.actuator(paraflex.ACTUATOR).trnid[0])).name


def main() -> None:
    """Spin the node with a multi-threaded executor (action runs beside services)."""
    rclpy.init()
    node = SimNode()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.renderer.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
