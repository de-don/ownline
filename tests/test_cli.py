"""The command line, the directories and what is shipped in the package."""
import os
import subprocess
import sys

import pytest

from ownline import cli, paths
from ownline.task import load_task


def ownline(*args, **env):
    return subprocess.run([sys.executable, "-m", "ownline", *args], capture_output=True, text=True,
                          env={**os.environ, **env})


def test_help_lists_the_commands():
    done = ownline("--help")
    assert done.returncode == 0
    for command in ("setup", "doctor", "call", "init-task", "offline", "agent"):
        assert command in done.stdout


@pytest.mark.parametrize("command", ["setup", "doctor", "call", "init-task", "offline", "agent", "diag", "dial"])
def test_every_command_has_help(command):
    done = ownline(command, "--help")
    assert done.returncode == 0, done.stderr


def test_init_task_writes_a_private_template_once(capsys):
    assert cli.main(["init-task", "my-barber", "--lang", "ru"]) == 0
    path = paths.TASKS / "my-barber.toml"
    assert load_task(path).disclose and paths.task_file("my-barber") == path
    assert cli.main(["init-task", "my-barber"]) == 1
    assert cli.main(["init-task", "../x"]) == 2


def test_call_refuses_a_task_without_a_phone(capsys):
    assert cli.main(["call", "booking-en"]) == 2
    assert "phone number" in capsys.readouterr().err


def test_directories_follow_xdg_and_overrides(tmp_path):
    code = "from ownline import paths; import os; print(paths.MODELS, paths.CALLS, paths.TASKS, os.environ['HF_HUB_CACHE'])"

    def run(**env):
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("OWNLINE_", "XDG_", "HF_"))}
        return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                              env={**clean, "HOME": str(tmp_path), **env}).stdout.split()

    home = tmp_path.resolve()
    data = home / ".local/share/ownline"
    assert run() == [f"{data}/models", f"{data}/calls", f"{home}/.config/ownline/tasks", f"{data}/models/hub"]
    assert run(XDG_DATA_HOME=f"{home}/d")[0] == f"{home}/d/ownline/models"
    assert run(OWNLINE_MODELS=f"{home}/m")[::3] == [f"{home}/m", f"{home}/m/hub"]


def test_the_package_ships_its_sources_and_examples():
    for name in ("calltap.swift", "callui.swift"):
        assert (paths.NATIVE / name).is_file()
    for name in ("booking-en", "booking-ru", "template-en", "template-ru"):
        assert (paths.EXAMPLES / f"{name}.toml").is_file()
