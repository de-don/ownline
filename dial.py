#!/usr/bin/env python3
"""Dial a number through the iPhone (Continuity). For a person at a terminal only: it asks to type CALL.

    .venv/bin/python dial.py --task tasks/booking-ru.toml
    .venv/bin/python dial.py +12025550123

macOS then shows its own confirmation; the call starts when you click "Call" there.
"""
import argparse
import re
import subprocess
import sys


def normalise(number: str) -> str:
    """The number as tel: needs it, or ValueError. Short (emergency, premium) numbers are refused."""
    if re.search(r"[^\d+\s()\-.]", number):
        raise ValueError(f"not a phone number: {number!r}")
    digits = re.sub(r"[^\d+]", "", number)
    if not re.fullmatch(r"\+?\d{7,15}", digits):
        raise ValueError(f"not a full phone number (7-15 digits, short numbers are refused): {number!r}")
    return digits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("number", nargs="?")
    parser.add_argument("--task", help="take `phone` from this task file")
    args = parser.parse_args()
    number = args.number
    if not number and args.task:
        from ownline.task import load_task

        number = load_task(args.task).phone
    if not number:
        parser.error("give a number, or a task file with `phone`")
    try:
        number = normalise(number)
    except ValueError as e:
        parser.error(str(e))
    if not sys.stdin.isatty():
        print("refused: dialling needs a person at a terminal", file=sys.stderr)
        return 2
    if input(f"Call {number} through the iPhone? Type CALL: ").strip() != "CALL":
        print("Cancelled.")
        return 1
    subprocess.run(["/usr/bin/open", f"tel://{number}"], check=True)
    print("Opened. Press Call in the macOS dialog. Hang up by hand.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
