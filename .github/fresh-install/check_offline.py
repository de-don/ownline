"""`ownline offline` exits 0 even when nothing was heard or said: look at what it saved."""
import json
import sys
from pathlib import Path

run = max((Path.home() / ".local/share/ownline/out").glob(f"{sys.argv[1]}-*"), key=lambda p: p.stat().st_mtime)
rows = json.loads((run / "latency.json").read_text())
assert rows and all(r["first_audio"] is not None and "stt_done" in r for r in rows), rows
print(f"ok: {len(rows)} turns heard and answered")
