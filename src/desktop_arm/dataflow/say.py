"""Dataflow node `say` (dynamic): send one command to the running arm and print its progress.

    python -m desktop_arm.dataflow.say "put the toy lion on the orange saucer"
    python -m desktop_arm.dataflow.say look

Needs `dora run dataflow/tabletop.yml` running. Exit code 0 when the arm reports success,
1 when it failed or refused, 2 when no result came within --timeout seconds.
"""

import argparse

from dora import Node

from desktop_arm.dataflow import messages


def main() -> int:
    """Send the command, print each stage, then the result."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", nargs="+", help='e.g. "pick up the toy lion", or look')
    parser.add_argument("--timeout", type=float, default=180.0, help="seconds to wait")
    args = parser.parse_args()
    text = " ".join(args.command)
    node = Node("say")
    node.send_output("command", messages.text(text))
    while (event := node.next(timeout=args.timeout)) is not None:
        if event["type"] == "STOP":
            break
        if event["type"] != "INPUT":
            continue
        if event["id"] == "stage":
            print(f"  {event['value'][0].as_py()}", flush=True)
        elif event["id"] == "result":
            result = event["value"].to_pylist()[0]
            if result["command"] != text:
                continue  # an earlier command's result
            print(("PASS " if result["ok"] else "FAIL ") + result["summary"])
            for note in result["notes"]:
                print(f"  {note}")
            if result["error_mm"]:
                print(f"  {result['error_mm']} mm from the goal (sim ground truth)")
            return 0 if result["ok"] else 1
    print(f"no result within {args.timeout:.0f} s")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
