"""Poll a running kernel's log until a pattern shows up or it stops. Usage: wait_log.py NAME REGEX"""
import re, subprocess, sys, time
from kaggle_ctl import KAGGLE, ref

name, pattern = sys.argv[1], sys.argv[2]
run = lambda *a: subprocess.run([str(KAGGLE), "kernels", *a, ref(name)], capture_output=True, text=True,
                                encoding="utf-8", errors="replace")
deadline = time.time() + 900
text = ""
while time.time() < deadline:
    p = run("logs"); text = p.stdout + p.stderr
    hits = [l for l in text.replace("\\n", "\n").splitlines() if re.search(pattern, l)]
    status = run("status").stdout
    if hits or ("RUNNING" not in status and "QUEUED" not in status):
        print("\n".join(h[:200] for h in hits[:12]) or text[-2000:]); print(status.strip()); sys.exit(0)
    time.sleep(60)
print("pattern not seen after 15 min; last log:\n", text[-1500:])
