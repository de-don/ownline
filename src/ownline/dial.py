"""Dial a number through the iPhone (Continuity). For a person at a terminal only: it asks to type CALL.

    ownline dial --task my-task
    ownline dial +12025550123

macOS then shows its own confirmation; the call starts when you click "Call" there.
"""
import argparse
import subprocess
import sys

from .paths import task_file
from .phone import normalise


def arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("number", nargs="?")
    parser.add_argument("--task", help="take `phone` from this task")


def main(args: argparse.Namespace) -> int:
    number = args.number
    if not number and args.task:
        from .task import load_task

        number = load_task(task_file(args.task)).phone
    try:
        number = normalise(number or "")
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    if not sys.stdin.isatty():
        print("refused: dialling needs a person at a terminal", file=sys.stderr)
        return 2
    if input(f"Call {number} through the iPhone? Type CALL: ").strip() != "CALL":
        print("Cancelled.")
        return 1
    subprocess.run(["/usr/bin/open", f"tel://{number}"], check=True)
    print("Opened. Press Call in the macOS dialog. Hang up by hand.")
    return 0
