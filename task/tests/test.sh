#!/bin/sh
set -eu

# Harbor reads this reward after the agent stops. Only the game server scores moves.
python - <<'VERIFY'
import json
from pathlib import Path
from urllib.request import urlopen

with urlopen("http://pips:8775/state", timeout=10) as response:
    reward = json.load(response)["reward"]

Path("/logs/verifier/reward.txt").write_text(f"{reward}\n")
VERIFY
