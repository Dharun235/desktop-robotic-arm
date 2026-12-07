"""ROS 2 node: pick and place what is typed or clicked, with MoveIt driving the arm.

Inputs (Foxglove: a Publish panel for /command, the 3D panel's "Publish point" for clicks):

- /command (std_msgs/String): what to move and where, "put the toy lion on the saucer"
- /clicked_point (geometry_msgs/PointStamped, world): first the object, then a dish or a
  bare spot on the table

Outputs, for watching and debugging (ros/foxglove_layout.json shows them all):

- /status (std_msgs/String): one line per step: survey, plan, each move, done or why not
- /survey/image (sensor_msgs/Image): the three survey views side by side, the robot's own
  pixels darkened and the chosen objects' masks tinted and labelled
- /scan (sensor_msgs/PointCloud2, world): the survey's stereo points in colour
- /objects (visualization_msgs/MarkerArray, world): chosen objects with labels, the goal
  spot, the obstacle columns MoveIt avoids, and the gripper poses it will go through

The only sensors are the wrist camera's colour images (/wrist_cam/image_raw) and the joint
readings (/joint_states): `tabletop` chooses, `grasp` picks the gripper poses, MoveIt solves
them (pick_ik), checks collisions against the robot, table, riser and the surveyed height
map, plans (OMPL) and executes through ros2_control. Open loop: each motion runs to its end.

    python -m desktop_arm.arm_node          # started by ros/sim.launch.py
"""

import logging
import os
import queue
import sys
import threading
import time

import cv2
import mujoco
import numpy as np
import rclpy
from geometry_msgs.msg import Point, PointStamped, Pose
from moveit.core.robot_state import RobotState
from moveit.planning import MoveItPy
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
from rclpy.duration import Duration
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2, PointField
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import ColorRGBA, Float64MultiArray, String
from visualization_msgs.msg import Marker, MarkerArray

from desktop_arm import grasp, heightmap, localize, paraflex, ros_config, runlog, scene, stereo
from desktop_arm.frames import Camera
from desktop_arm.grounding import Goal
from desktop_arm.tabletop import SURVEY, SURVEY_PANS, Tabletop, view

log = logging.getLogger(__name__)

WORLD = "world"
OPTICAL = f"{scene.CAMERA}_optical"
GRIPPER_LINKS = ("gripper", *scene.JAW_JOINTS)  # may touch the object being grasped
IK_TIMEOUT = 0.1  # s per pose; pick_ik usually answers in a few ms
IK_TOLERANCE = 0.002  # m between the asked and the solved tcp position
JAW_SECONDS = 2.0  # sim s: the jaw needs this long to close from fully open; at 1 s the fins
# still hid part of an object
SETTLE_SECONDS = 0.3  # sim s after a motion before a picture: the arm stops swaying
OBSTACLE_CELL = 0.01  # m; height-map cells are pooled into columns this wide for MoveIt
LIFT = 0.002  # m; boxes start this far above what they stand on, else MoveIt counts the
# touch as a collision with the table
CLOUD_STRIDE = 4  # every 4th pixel each way of a survey view goes into /scan
IMAGE_STRIDE = 3  # /survey/image shows each 960 px view at 320 px
TINT = np.array([60, 220, 90])  # chosen objects' masks in /survey/image
# /status, /scan, /survey/image and /objects change once per job: keep the last message for
# subscribers that join later (Foxglove opened after the survey, `ros2 topic echo`)
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class ArmNode(Node):
    """Subscriptions, publishers and the latest readings; the work runs in `Worker`."""

    def __init__(self):
        super().__init__("arm", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.jobs: queue.Queue = queue.Queue()
        self.joints: dict[str, float] = {}
        self.image: Image | None = None
        self.info: CameraInfo | None = None
        self.create_subscription(JointState, "/joint_states", self._on_joints, 10)
        self.create_subscription(Image, f"/{scene.CAMERA}/image_raw", self._on_image, 2)
        self.create_subscription(CameraInfo, f"/{scene.CAMERA}/camera_info", self._on_info, 2)
        self.create_subscription(String, "/command", lambda m: self.jobs.put(("say", m.data)), 10)
        self.create_subscription(PointStamped, "/clicked_point",
                                 lambda m: self.jobs.put(("click", m.point)), 10)
        self.jaw = self.create_publisher(
            Float64MultiArray, f"/{ros_config.GRIPPER_CONTROLLER}/commands", 1)
        self.status = self.create_publisher(String, "/status", LATCHED)
        self.scan = self.create_publisher(PointCloud2, "/scan", LATCHED)
        self.survey_image = self.create_publisher(Image, "/survey/image", LATCHED)
        self.markers = self.create_publisher(MarkerArray, "/objects", LATCHED)

    def _on_joints(self, msg: JointState) -> None:
        self.joints.update(zip(msg.name, msg.position, strict=True))

    def _on_image(self, msg: Image) -> None:
        self.image = msg

    def _on_info(self, msg: CameraInfo) -> None:
        self.info = msg

    def say(self, text: str) -> None:
        """Publish a status line and log it."""
        log.info("%s", text)
        self.get_logger().info(text)
        self.status.publish(String(data=text))

    def now(self) -> Time:
        """Simulation time."""
        return self.get_clock().now()

    def wait(self, seconds: float) -> None:
        """Sleep `seconds` of simulation time (the sim may run slower than the wall clock)."""
        end = self.now() + Duration(seconds=seconds)
        while self.now() < end:
            time.sleep(0.01)


class Worker:
    """Runs survey, choosing and motion for one job at a time."""

    def __init__(self, node: ArmNode, robot: MoveItPy):
        self.node, self.robot = node, robot
        self.arm = robot.get_planning_component("arm")
        self.model = robot.get_robot_model()
        self.monitor = robot.get_planning_scene_monitor()
        with self.monitor.read_only() as planning:
            self.pan_xy = planning.current_state.get_global_link_transform("shoulder")[:2, 3]
        self.table = Tabletop(self.pan_xy)
        self.own = scene.OwnBody()
        self.picked = None  # first click: the object to move

    def run(self) -> None:
        """Survey, then serve jobs forever."""
        while self.node.info is None or len(self.node.joints) < len(scene.ARM_JOINTS):
            time.sleep(0.1)
        self.node.say("loading models (about 25 s)")
        self.table.load_models()
        self._survey()
        while rclpy.ok():
            kind, value = self.node.jobs.get()
            try:
                if kind == "say":
                    # reading and finding take about a minute on CPU: say it was heard
                    self.node.say(f"reading: {value}")
                    self._carry_out(self.table.plan(value))
                else:
                    self._click(value)
            except ValueError as error:
                self.node.say(f"cannot: {error}")
                log.warning("refused: %s", error)
            except Exception as error:  # a bug must not stop the node: report and go on
                log.exception("failed")
                self.node.say(f"error: {error!r}")

    def _click(self, point: Point) -> None:
        """First click picks the object, the next its destination; then it is carried out."""
        if self.picked is None:
            chosen = self.table.select_at((point.x, point.y))
            if chosen is None:
                raise ValueError("that is bare table; click an object first")
            self.picked = chosen[0]
            self._show([self.picked], None)
            self._publish_views([(*self.table.clicked[self.picked], self.picked.label)])
            self.node.say(f"picked the {', '.join(chosen[1][:3])}: now click a dish or a spot")
            return
        target = self.table.select_at((point.x, point.y))
        obj, self.picked = self.picked, None
        if target is None:
            goal = self.table.plan_clicked(obj, None, (point.x, point.y))
        else:
            goal = self.table.plan_clicked(obj, target[0], None)
        self._carry_out(goal)

    def _carry_out(self, goal: Goal) -> None:
        """Solve every pose of `goal` first (ValueError before moving), then run them."""
        self.node.say(f"plan: {goal.summary}")
        plan = grasp.plan(goal, self.table.hmap)
        self._publish_views(self.table.marked)
        columns = self._obstacles(goal)
        self._show([goal.obj], goal, columns)
        pick = self._solve(plan.pick)
        place = self._solve(plan.place, pick[-1], self._tcp(pick[1]))
        self._show([goal.obj], goal, columns, [*pick, *place])
        self._jaw(plan.opening)
        self._move(pick[0], "approach")
        self._move(pick[1], "descend")
        self._jaw(0.0)
        self._attach(goal.obj, True)
        self._move(pick[2], "lift")
        self._move(place[0], "carry")
        self._move(place[1], "place")
        self._jaw(paraflex.MAX_GAP)  # fully open: at the pick width a jaw tipped a figure
        self._attach(goal.obj, False)
        self._move(place[2], "retreat")
        self.node.say(f"done: {goal.summary}")
        self._survey()  # the table changed

    def _survey(self) -> None:
        """Sweep the wrist camera over the table and take stereo views; publish the scan."""
        self.node.say("surveying the table")
        self._jaw(0.0)  # closed: the fins stay compact and out of view
        views = []
        for pan in SURVEY_PANS:
            pose = SURVEY.copy()
            pose[0] = pan
            self._move(pose, "survey")
            first = self._picture()
            turn = stereo.base_turn(first[1], self.pan_xy)
            others = []
            for side in (turn, -turn):
                turned = pose.copy()
                turned[0] += side
                self._move(turned, "stereo")
                others.append(self._picture())
            views.append(view(first, others))
        self.table.survey(views)
        self._publish_scan()
        self._publish_views([])
        self._show([], None)  # the last job's markers no longer match the table
        self._move(scene.PARK, "park")
        self.node.say("ready: type in /command or click an object in the 3D view")

    def _picture(self) -> tuple[np.ndarray, Camera, np.ndarray]:
        """A wrist-camera picture taken after the arm stopped, its pose and the robot's pixels."""
        self.node.wait(SETTLE_SECONDS)
        asked = self.node.now()
        while self.node.image is None or Time.from_msg(self.node.image.header.stamp) < asked:
            time.sleep(0.01)
        msg, info = self.node.image, self.node.info
        rgb = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)[..., :3]
        with self.monitor.read_only() as planning:
            optical = planning.current_state.get_global_link_transform(OPTICAL)
        # MuJoCo-style camera axes (`frames.Camera`): looks along -z with y up.
        rotation = optical[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        fovy = float(np.degrees(2 * np.arctan(info.height / 2 / info.k[4])))
        camera = Camera(fovy, msg.height, msg.width, optical[:3, 3].copy(), rotation)
        return rgb.copy(), camera, self.own.pixels(dict(self.node.joints))

    def _solve(self, spot: grasp.Spot, start: np.ndarray | None = None,
               held: np.ndarray | None = None) -> list[np.ndarray]:
        """Arm joints for every height of `spot`, in one orientation; ValueError if none fits.

        `held`: tcp pose the object was gripped at (see `grasp.poses`).
        """
        with self.monitor.read_only() as planning:
            current = planning.current_state.get_joint_group_positions("arm")
            for poses in grasp.poses(spot, self.pan_xy, held):
                seed = current if start is None else start
                solved = []
                for pose in poses:
                    state = RobotState(self.model)
                    state.set_joint_group_positions("arm", seed)
                    state.update()
                    if not state.set_from_ik("arm", _pose_msg(pose), "tcp", IK_TIMEOUT):
                        break
                    state.update()
                    miss = np.linalg.norm(state.get_global_link_transform("tcp")[:3, 3]
                                          - pose[:3, 3])
                    if miss > IK_TOLERANCE or planning.is_state_colliding(state, "arm"):
                        break
                    seed = state.get_joint_group_positions("arm")
                    solved.append(seed)
                if len(solved) == len(poses):
                    return solved
        reach = np.hypot(*(np.array(spot.xy) - self.pan_xy))
        lean = "" if held is None else (
            f" with the {np.degrees(np.arccos(-held[2, 2])):.0f} deg lean it was picked with")
        raise ValueError(f"cannot reach ({spot.xy[0]:.3f}, {spot.xy[1]:.3f}) at "
                         f"{min(spot.heights) * 1000:.0f} mm, {reach * 100:.0f} cm from the "
                         f"base{lean}, without touching anything")

    def _tcp(self, joints: np.ndarray) -> np.ndarray:
        """World pose (4x4) of `tcp` at arm `joints`."""
        state = RobotState(self.model)
        state.set_joint_group_positions("arm", joints)
        state.update()
        return state.get_global_link_transform("tcp")

    def _move(self, joints: np.ndarray, stage: str) -> None:
        """Plan to arm `joints` around what MoveIt knows, and run it to the end."""
        self.node.say(f"move: {stage}")
        goal = RobotState(self.model)
        goal.set_joint_group_positions("arm", np.asarray(joints, float))
        goal.update()
        self.arm.set_start_state_to_current_state()
        self.arm.set_goal_state(robot_state=goal)
        result = self.arm.plan()
        if not result:
            raise ValueError(f"no collision-free path for the {stage} move")
        status = self.robot.execute(result.trajectory, controllers=[])
        if status.status != "SUCCEEDED":
            raise ValueError(f"the {stage} move did not run to its end: {status.status}")

    def _jaw(self, gap: float) -> None:
        """Open the fin tips to `gap` m (0 = closed tight) and wait for the jaw."""
        position = paraflex.JAW_CLOSED if gap <= 0 else paraflex.jaw_position(gap)
        self.node.jaw.publish(Float64MultiArray(data=[position]))
        self.node.wait(JAW_SECONDS)

    def _obstacles(self, goal: Goal) -> list[tuple[np.ndarray, float]]:
        """Give MoveIt the surveyed heights as boxes, and the object to move as its own box.

        The gripper may touch that object: it is about to close on it. Where it goes,
        grounding has already checked that nothing stands above the support: the support is
        one flat box there, so the object's box may sink into a dish's rim columns. Returns
        the columns given, (x, y) and top.
        """
        hmap = self.table.hmap
        obj = goal.obj
        radius = obj.size / 2 + grasp.PATH_MARGIN
        skip = hmap.disc((obj.x, obj.y), radius) | hmap.disc(goal.place_xy, radius)
        with self.monitor.read_write() as planning:
            planning.remove_all_collision_objects()
            if goal.support_top > 2 * LIFT:
                planning.apply_collision_object(_box("support", (
                    obj.size, obj.size, goal.support_top - 2 * LIFT), (
                    *goal.place_xy, goal.support_top / 2), 0.0))
            # lower ones cannot be hit: the fins clear the table by MIN_GRIP_Z
            columns = [(xy, top) for xy, top in _columns(hmap, skip) if top > 2 * LIFT]
            for index, (xy, top) in enumerate(columns):
                planning.apply_collision_object(_box(f"table_{index}", (
                    OBSTACLE_CELL, OBSTACLE_CELL, top - LIFT), (*xy, (top + LIFT) / 2), 0.0))
            bottom = obj.base + LIFT
            planning.apply_collision_object(_box("object", (
                obj.width, obj.length, obj.top - bottom), (obj.x, obj.y, (obj.top + bottom) / 2),
                obj.yaw))
            for link in GRIPPER_LINKS:
                planning.allowed_collision_matrix.set_entry("object", link, True)
        return columns

    def _attach(self, obj: localize.Object3D, holding: bool) -> None:
        """Carry the object's box on the gripper (planning avoids hitting things with it)."""
        attached = AttachedCollisionObject(link_name="gripper", touch_links=list(GRIPPER_LINKS))
        attached.object.id = "object"
        attached.object.header.frame_id = WORLD
        attached.object.operation = CollisionObject.ADD if holding else CollisionObject.REMOVE
        with self.monitor.read_write() as planning:
            planning.process_attached_collision_object(attached)
            if not holding:
                planning.remove_all_collision_objects()

    def _publish_scan(self) -> None:
        """Publish the survey's stereo points, in colour, as one cloud in the world frame."""
        points, colours = [], []
        for shown in self.table.views:
            keep = ~shown.robot[::CLOUD_STRIDE, ::CLOUD_STRIDE]
            world = shown.camera.to_world(shown.camera.back_project(shown.depth))
            points.append(world[::CLOUD_STRIDE, ::CLOUD_STRIDE][keep])
            colours.append(shown.rgb[::CLOUD_STRIDE, ::CLOUD_STRIDE][keep])
        xyz, rgb = np.concatenate(points).astype(np.float32), np.concatenate(colours)
        finite = np.isfinite(xyz).all(axis=1)
        self.node.scan.publish(_cloud(xyz[finite], rgb[finite], self.node.now()))

    def _publish_views(self, marked: list[tuple[int, np.ndarray, str]]) -> None:
        """Publish the survey views side by side, `marked` (view, mask, label) tinted."""
        tiles = []
        for index, shown in enumerate(self.table.views):
            tile = shown.rgb.astype(np.float32)
            tile[shown.robot] *= 0.35
            for at, pixels, label in marked:
                if at != index:
                    continue
                rows, cols = pixels[:, 0], pixels[:, 1]
                tile[rows, cols] = 0.4 * tile[rows, cols] + 0.6 * TINT
                cv2.putText(tile, label, (int(cols.min()), max(int(rows.min()) - 8, 30)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3)
            tiles.append(tile[::IMAGE_STRIDE, ::IMAGE_STRIDE].astype(np.uint8))
        mosaic = np.ascontiguousarray(np.concatenate(tiles, axis=1))
        msg = Image(height=mosaic.shape[0], width=mosaic.shape[1], encoding="rgb8",
                    step=3 * mosaic.shape[1], data=mosaic.tobytes())
        msg.header.frame_id, msg.header.stamp = OPTICAL, self.node.now().to_msg()
        self.node.survey_image.publish(msg)

    def _show(self, objects: list[localize.Object3D], goal: Goal | None,
              columns: list[tuple[np.ndarray, float]] = (),
              joints: list[np.ndarray] = ()) -> None:
        """Publish the chosen objects with labels, the goal spot, the obstacle columns and
        the tcp at each solved `joints`."""
        markers = MarkerArray(markers=[Marker(action=Marker.DELETEALL)])
        stamp = self.node.now().to_msg()
        for index, obj in enumerate(objects):
            box = Marker(type=Marker.CUBE, id=2 * index, ns="objects")
            box.pose = _box_pose((obj.x, obj.y, obj.base + obj.height / 2), obj.yaw)
            box.scale.x, box.scale.y, box.scale.z = obj.width, obj.length, max(obj.height, 1e-3)
            box.color = ColorRGBA(r=0.1, g=0.8, b=0.3, a=0.5)
            text = Marker(type=Marker.TEXT_VIEW_FACING, id=2 * index + 1, ns="objects",
                          text=obj.label)
            text.pose = _box_pose((obj.x, obj.y, obj.top + 0.03), 0.0)
            text.scale.z = 0.02
            text.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
            markers.markers += [box, text]
        if goal is not None:
            spot = Marker(type=Marker.CYLINDER, id=100, ns="goal")
            spot.pose = _box_pose((*goal.place_xy, goal.support_top + 0.001), 0.0)
            spot.scale.x = spot.scale.y = goal.obj.size
            spot.scale.z = 0.002
            spot.color = ColorRGBA(r=1.0, g=0.6, b=0.1, a=0.7)
            markers.markers.append(spot)
        if columns:
            boxes = Marker(type=Marker.CUBE_LIST, id=200, ns="obstacles")
            boxes.pose.orientation.w = 1.0
            boxes.scale.x = boxes.scale.y = OBSTACLE_CELL
            boxes.scale.z = 0.002
            boxes.points = [Point(x=float(xy[0]), y=float(xy[1]), z=top) for xy, top in columns]
            boxes.color = ColorRGBA(r=0.9, g=0.2, b=0.2, a=0.6)
            markers.markers.append(boxes)
        for index, arm in enumerate(joints):
            tcp = self._tcp(arm)
            arrow = Marker(type=Marker.ARROW, id=300 + index, ns="grasp")
            arrow.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in
                            (tcp[:3, 3] - 0.04 * tcp[:3, 2], tcp[:3, 3])]
            arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.003, 0.006, 0.008
            arrow.color = ColorRGBA(r=0.2, g=0.5, b=1.0, a=0.9)
            markers.markers.append(arrow)
        for marker in markers.markers[1:]:
            marker.header.frame_id, marker.header.stamp = WORLD, stamp
        self.node.markers.publish(markers)


def _columns(hmap: heightmap.HeightMap, skip: np.ndarray):
    """(x, y) centre and top of every OBSTACLE_CELL column the height map saw something in."""
    seen = np.isfinite(hmap.heights) & (hmap.heights > localize.MIN_HEIGHT) & ~skip
    centres = hmap.centres()[seen]
    tops = hmap.heights[seen]
    cells = np.floor(centres / OBSTACLE_CELL).astype(int)
    for cell in np.unique(cells, axis=0):
        inside = (cells == cell).all(axis=1)
        yield (cell + 0.5) * OBSTACLE_CELL, float(tops[inside].max())


def _box_pose(centre, yaw: float) -> Pose:
    """Pose at `centre` (x, y, z) turned `yaw` about z."""
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = map(float, centre)
    pose.orientation.z, pose.orientation.w = float(np.sin(yaw / 2)), float(np.cos(yaw / 2))
    return pose


def _box(name: str, size, centre, yaw: float) -> CollisionObject:
    """A box collision object in the world frame."""
    obj = CollisionObject(id=name, operation=CollisionObject.ADD)
    obj.header.frame_id = WORLD
    obj.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=list(map(float, size)))]
    obj.primitive_poses = [_box_pose(centre, yaw)]
    return obj


def _pose_msg(pose: np.ndarray) -> Pose:
    """geometry_msgs Pose of a 4x4 transform."""
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, pose[:3, :3].ravel())
    msg = Pose()
    msg.position.x, msg.position.y, msg.position.z = map(float, pose[:3, 3])
    msg.orientation.w, msg.orientation.x, msg.orientation.y, msg.orientation.z = map(float, quat)
    return msg


def _cloud(xyz: np.ndarray, rgb: np.ndarray, stamp: Time) -> PointCloud2:
    """PointCloud2 (x, y, z, rgb) in the world frame."""
    packed = (rgb[:, 0].astype(np.uint32) << 16) | (rgb[:, 1].astype(np.uint32) << 8) | \
        rgb[:, 2].astype(np.uint32)
    data = np.zeros(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])
    data["x"], data["y"], data["z"], data["rgb"] = xyz[:, 0], xyz[:, 1], xyz[:, 2], packed
    msg = PointCloud2(height=1, width=len(xyz), is_bigendian=False, point_step=16,
                      row_step=16 * len(xyz), is_dense=True, data=data.tobytes())
    msg.fields = [PointField(name=name, offset=4 * i, datatype=kind, count=1) for i, (name, kind)
                  in enumerate((("x", PointField.FLOAT32), ("y", PointField.FLOAT32),
                                ("z", PointField.FLOAT32), ("rgb", PointField.UINT32)))]
    msg.header.frame_id, msg.header.stamp = WORLD, stamp.to_msg()
    return msg


def main() -> int:
    """Start MoveIt and the node; serve jobs until shut down."""
    print(f"log: {runlog.start('arm')}", flush=True)
    rclpy.init()
    node = ArmNode()
    robot = MoveItPy(node_name="moveit", config_dict=ros_config.moveit())
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    try:
        Worker(node, robot).run()
    except KeyboardInterrupt:
        pass
    sys.stdout.flush()
    os._exit(0)  # MoveItPy segfaults in its destructor (exit 139), even after shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
