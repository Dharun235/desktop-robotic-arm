"""Send one typed command to the arm and print stage feedback and the measured result.

    ros2 run desktop_arm_ros say "put the red cube on the white plate"
    ros2 run desktop_arm_ros say --list        # what the camera sees

Exit code 0 on success, 1 on a failed or rejected command, 2 when the node is not running.
"""

import argparse

import rclpy
from desktop_arm_interfaces.action import PickPlace
from desktop_arm_interfaces.srv import ListObjects
from rclpy.action import ActionClient
from rclpy.node import Node


def list_objects(node: Node) -> int:
    """Print the objects the sim node's camera sees."""
    client = node.create_client(ListObjects, "list_objects")
    if not client.wait_for_service(timeout_sec=10.0):
        print("no 'list_objects' service: is sim_node running?")
        return 2
    future = client.call_async(ListObjects.Request())
    rclpy.spin_until_future_complete(node, future)
    for obj in future.result().objects:
        p = obj.top_center
        print(f"{obj.label:8s} {obj.kind:6s} at ({p.x:.3f}, {p.y:.3f}) "
              f"height {obj.height * 1000:.0f} mm {obj.width * 1000:.0f} x "
              f"{obj.length * 1000:.0f} mm")
    return 0


def send(node: Node, command: str) -> int:
    """Send `command` as a PickPlace goal and wait for the result."""
    client = ActionClient(node, PickPlace, "pick_place")
    if not client.wait_for_server(timeout_sec=10.0):
        print("no 'pick_place' action server: is sim_node running?")
        return 2
    goal_future = client.send_goal_async(
        PickPlace.Goal(command=command),
        feedback_callback=lambda msg: print(f"  ... {msg.feedback.stage}"))
    rclpy.spin_until_future_complete(node, goal_future)
    handle = goal_future.result()
    if not handle.accepted:
        print("rejected: the arm is busy")
        return 1
    result_future = handle.get_result_async()
    rclpy.spin_until_future_complete(node, result_future)
    result = result_future.result().result
    if result.summary:
        print(f"plan: {result.summary}")
    print(f"{'PASS' if result.success else 'FAIL'}: {result.message}"
          + (f" error {result.error_mm:.1f} mm" if result.success else ""))
    return 0 if result.success else 1


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", nargs="*", help="instruction, e.g. pick up the blue cube")
    parser.add_argument("--list", action="store_true", help="list detected objects")
    args, _ = parser.parse_known_args()  # ros2 run may append --ros-args
    if not args.list and not args.command:
        parser.error("give a command or --list")
    rclpy.init()
    node = rclpy.create_node("desktop_arm_say")
    try:
        return list_objects(node) if args.list else send(node, " ".join(args.command))
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
