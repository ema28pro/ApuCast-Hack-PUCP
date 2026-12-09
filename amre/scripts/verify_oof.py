"""Check every downloaded prediction file can be read completely; optionally delete broken ones so they re-download."""
import sys
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1] / "kaggle_output"
bad = []
for f in root.rglob("*.npz"):
    try:
        np.load(f)["q"]
    except Exception:
        bad.append(f)
print(len(bad), "broken:", [f"{f.relative_to(root).as_posix()} {f.stat().st_size}" for f in bad][:60])
if "--delete" in sys.argv:
    for f in bad:
        f.unlink()
