#!/bin/sh
# One call: the agent's voice goes into BlackHole 2ch, which becomes the default microphone until exit, and the system
# output becomes BlackHole 16ch (otherwise Apple's voice processing silences the uplink). The other side is taken from
# a process tap and played to you on your previous output. Needs: brew install switchaudio-osx blackhole-2ch blackhole-16ch
# Usage: ./call.sh tasks/booking-en.toml
cd "$(dirname "$0")" || exit 1
[ -n "$1" ] || { echo "usage: ./call.sh TASK.toml" >&2; exit 2; }
SAS=$(command -v SwitchAudioSource) || { echo "SwitchAudioSource not found: brew install switchaudio-osx" >&2; exit 1; }
old_in=$("$SAS" -c -t input)
old_out=$("$SAS" -c -t output)
restore() {
    "$SAS" -t input -s "$old_in" >/dev/null; "$SAS" -t output -s "$old_out" >/dev/null
    echo "Audio devices restored: input $old_in, output $old_out"
}
trap restore EXIT
trap 'exit 130' INT TERM HUP
"$SAS" -t input -s "BlackHole 2ch" >/dev/null || exit 1
"$SAS" -t output -s "BlackHole 16ch" >/dev/null || exit 1
.venv/bin/python run.py --task "$1" --llm haiku --output "BlackHole 2ch" --monitor "$old_out"
