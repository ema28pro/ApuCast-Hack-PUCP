"""Poll a private kernel until it stops running (no LLM involved). Usage: wait_kernel.py NAME"""
import subprocess, sys, time
from kaggle_ctl import KAGGLE, ref

deadline = time.time() + 4 * 3600
while time.time() < deadline:
    p = subprocess.run([str(KAGGLE), "kernels", "status", ref(sys.argv[1])], capture_output=True, text=True)
    out = (p.stdout + p.stderr).strip()
    if p.returncode == 0 and "RUNNING" not in out and "QUEUED" not in out:
        print(out); sys.exit(0)
    time.sleep(90)
print("still running after 4 h"); sys.exit(1)
