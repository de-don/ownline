"""Tests never touch the user's data directories."""
import os
import tempfile

for name in ("OWNLINE_DATA", "OWNLINE_MODELS", "OWNLINE_CALLS", "OWNLINE_TASKS", "OWNLINE_LLM", "OWNLINE_LLM_MODEL"):
    os.environ.pop(name, None)
os.environ["OWNLINE_DATA"] = tempfile.mkdtemp(prefix="ownline-test-")
os.environ["OWNLINE_TASKS"] = os.environ["OWNLINE_DATA"] + "/tasks"
