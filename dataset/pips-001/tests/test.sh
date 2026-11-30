#!/bin/sh
set -eu

python - <<'VERIFY'
import json
from pathlib import Path
from urllib.request import urlopen

with urlopen("http://pips:8775/state", timeout=10) as response:
    reward = json.load(response)["reward"]

Path("/logs/verifier/reward.txt").write_text(f"{reward}\n")
VERIFY
