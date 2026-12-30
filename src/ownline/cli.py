"""ownline: an AI assistant that talks on phone calls placed through your own iPhone.

Start with `ownline setup`, then `ownline doctor`, `ownline init-task NAME` and `ownline call NAME`.
"""
import argparse
import importlib
import json
import os
import sys

from . import __version__

# name: (module, one line of help). Imported only when used: the models' libraries are slow to load.
MODULES = {
    "setup": ("setup", "download the models and compile the Swift helpers"),
    "doctor": ("doctor", "check what is missing for a call"),
    "offline": ("offline", "run the whole pipeline with a synthesised caller, no phone"),
    "agent": ("agent", "talk on a call that is already dialled (what `call` and `answer` run)"),
    "diag": ("diag", "audio diagnostics during a call"),
    "dial": ("dial", "dial by hand, with a typed confirmation"),
}
NO_HUB = ("call", "answer", "agent")      # `setup` has downloaded everything: a call must not wait for the network


def init_task(args: argparse.Namespace) -> int:
    from .paths import EXAMPLES, TASKS, private_directory

    path = private_directory(TASKS) / f"{args.name}.toml"
    if args.name != os.path.basename(args.name) or args.name.startswith("."):
        print("give a plain name, not a path", file=sys.stderr)
        return 2
    try:
        with open(path, "x") as f:
            f.write((EXAMPLES / f"template-{args.lang}.toml").read_text())
    except FileExistsError:
        print(f"{path} already exists", file=sys.stderr)
        return 1
    print(f"{path}\nFill in the goal, the facts and the phone, then: ownline call {args.name}")
    return 0


def call(args: argparse.Namespace) -> int:
    from .paths import task_file
    from .phone import normalise
    from .task import load_task
    from .unattended import call as place

    path = task_file(args.task)
    try:
        task = load_task(path)
        number = normalise(task.phone)
    except (OSError, ValueError, TypeError) as e:
        print(f"ownline call: {path}: {e}", file=sys.stderr)
        return 2
    if not task.disclose:
        print("disclose = false: the agent will not announce that it is an AI. The legal responsibility is yours.",
              file=sys.stderr)
    result = place(path, number, args.answer_timeout, args.max_duration, args.dry_run)
    return report(result)


def answer(args: argparse.Namespace) -> int:
    from . import callui, unattended
    from .paths import task_file
    from .task import load_task

    path = task_file(args.task)
    try:
        task = load_task(path)
    except (OSError, ValueError, TypeError) as e:
        print(f"ownline answer: {path}: {e}", file=sys.stderr)
        return 2
    if not task.disclose:
        print("disclose = false is ignored: on an incoming call the agent always says that it is an AI.", file=sys.stderr)
    if args.dry_run:
        callui.build()
        return report(unattended.look_for_incoming())
    return report(unattended.answer(path, args.wait_timeout, args.max_duration))


def report(result: dict) -> int:
    print(json.dumps(result, ensure_ascii=False, indent=2))
    ok = result["outcome"] in ("completed", "remote_hangup", "dry_run") and result.get("hangup_verified") is not False
    return 0 if ok else 1


def parser(command: str | None = None) -> argparse.ArgumentParser:
    """Only the module of the chosen `command` is imported for its arguments."""
    top = argparse.ArgumentParser(prog="ownline", description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    top.add_argument("--version", action="version", version=f"ownline {__version__}")
    commands = top.add_subparsers(dest="command", required=True, metavar="COMMAND")

    one = commands.add_parser("call", help="place one call unattended",
                              description="Places a REAL call to `phone` of the task, with no confirmation.")
    one.add_argument("task", help="task file, or the name of one in the tasks directory")
    one.add_argument("--answer-timeout", type=float, default=45, metavar="SECONDS")
    one.add_argument("--max-duration", type=float, default=300, metavar="SECONDS",
                     help="hang up this long after the answer (default %(default)s)")
    one.add_argument("--dry-run", action="store_true",
                     help="everything but the call: finds the call button, then presses Cancel")

    take = commands.add_parser("answer", help="wait for one incoming call and answer it (experimental)",
                               description="Waits for an incoming iPhone call, ACCEPTS it, whoever calls, and takes a "
                                           "message. Experimental: accepting has not been tested on a live call.")
    take.add_argument("task", help="task file, or the name of one in the tasks directory")
    take.add_argument("--wait-timeout", type=float, default=600, metavar="SECONDS",
                      help="give up when nobody has called for this long, once the agent is ready (default %(default)s)")
    take.add_argument("--max-duration", type=float, default=300, metavar="SECONDS",
                      help="hang up this long after accepting (default %(default)s)")
    take.add_argument("--dry-run", action="store_true",
                      help="only say whether an incoming call is on screen right now; presses nothing")

    new = commands.add_parser("init-task", help="write a new task file from a template")
    new.add_argument("name")
    new.add_argument("--lang", choices=("en", "ru"), default="en")

    for name, (module, text) in MODULES.items():
        sub = commands.add_parser(name, help=text, formatter_class=argparse.RawDescriptionHelpFormatter)
        if name == command:
            loaded = importlib.import_module(f".{module}", __package__)
            sub.description = loaded.__doc__
            loaded.arguments(sub)
    return top


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    command = next((a for a in argv if not a.startswith("-")), None)
    if command in NO_HUB:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")        # before huggingface_hub is imported
    args = parser(command).parse_args(argv)
    if args.command == "call":
        return call(args)
    if args.command == "answer":
        return answer(args)
    if args.command == "init-task":
        return init_task(args)
    return importlib.import_module(f".{MODULES[args.command][0]}", __package__).main(args)
