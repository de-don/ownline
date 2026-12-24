"""ownline call TASK.toml: dial, talk, hang up, and print where the transcript and recording are, as JSON."""
import argparse
import json
import sys
from pathlib import Path

from .phone import normalise
from .task import load_task
from .unattended import ANSWER_SECS, MAX_SECS, call


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ownline", description=__doc__)
    command = parser.add_subparsers(dest="command", required=True).add_parser(
        "call", help="place one call unattended", description="Places a REAL call to `phone` of the task.")
    command.add_argument("task", type=Path)
    command.add_argument("--answer-timeout", type=float, default=ANSWER_SECS, metavar="SECONDS")
    command.add_argument("--max-duration", type=float, default=MAX_SECS, metavar="SECONDS",
                         help="hang up this long after the answer (default %(default)s)")
    command.add_argument("--dry-run", action="store_true",
                         help="everything but the call: finds the call button, then presses Cancel")
    args = parser.parse_args(argv)
    try:
        number = normalise(load_task(args.task).phone)
    except (OSError, ValueError, TypeError) as e:
        parser.error(f"{args.task}: {e}")
    result = call(args.task, number, args.answer_timeout, args.max_duration, args.dry_run)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    ok = result["outcome"] in ("completed", "remote_hangup", "dry_run") and result.get("hangup_verified") is not False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
