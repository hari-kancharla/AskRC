"""Launch a config run with output redirected to a log file.

Usage: python research/tools/launch_run.py <config.json> <logpath>

Sets HF_HUB_OFFLINE=1 for the child so cached datasets/models are used
(avoids hangs when the Hub is unreachable from this environment).
"""

import os
import subprocess
import sys

config = sys.argv[1] if len(sys.argv) > 1 else None
logpath = sys.argv[2] if len(sys.argv) > 2 else "research/experiments/logs/tiny_smoke.log"

cmd = [sys.executable, "-u", "research/tools/run_config.py"]
if config:
    cmd.append(config)

env = dict(os.environ)
env["HF_HUB_OFFLINE"] = "1"

with open(logpath, "w", encoding="utf-8") as f:
    p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
print("exit", p.returncode)
