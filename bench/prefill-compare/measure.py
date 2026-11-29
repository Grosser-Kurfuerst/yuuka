"""Record benchmark standard output, peak process RSS, and UMA headroom."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

if len(sys.argv) < 4:
    sys.exit("usage: measure.py OUTPUT_DIR LABEL COMMAND [ARG ...]")
root, label, *cmd = sys.argv[1:]
base = Path(root) / label

def available_kib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])
    raise RuntimeError("MemAvailable missing")

available = [available_kib()]
with open(str(base) + ".out", "w") as output, open(str(base) + ".stderr", "w") as errors:
    proc = subprocess.Popen(cmd, stdout=output, stderr=errors)
    while True:
        pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
        if pid:
            proc.returncode = os.waitstatus_to_exitcode(status)
            break
        available.append(available_kib())
        time.sleep(0.25)
    available.append(available_kib())
    result = {"returncode": proc.returncode, "vmhwm_kib": usage.ru_maxrss,
              "available_min_kib": min(available), "memory_samples": len(available)}
    Path(str(base) + ".memory.json").write_text(json.dumps(result) + "\n")
    print(label, result, flush=True)
    if proc.returncode:
        print(Path(str(base) + ".stderr").read_text()[-6000:], file=sys.stderr)
        sys.exit(1)
