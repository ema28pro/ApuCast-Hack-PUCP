"""Submit ONE approved candidate (built by aprobar.py) to Kaggle, verify it, never retry.

python enviar.py NAME "message"
Checks before sending: the approved JSON exists, the CSV hash matches the JSON, the zip holds exactly that
CSV, and the hash was never submitted before. Uses the submit/ledger logic of PUCP-lab/cand.py.
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile

import lab

sys.path.insert(0, str(lab.LAB))
import cand  # noqa: E402

cand.OUT = lab.LAB / "aprobados"


def main():
    name, msg = sys.argv[1], sys.argv[2]
    rec = json.loads((lab.APROBADOS / f"{name}.json").read_text())
    csv = cand.OUT / f"{name}.csv"
    assert cand.sha(csv) == rec["csv_sha256"], "CSV changed since approval"
    with zipfile.ZipFile(cand.OUT / f"{name}.zip") as z:
        assert z.namelist() == [csv.name], z.namelist()
        assert hashlib.sha256(z.read(csv.name)).hexdigest() == rec["csv_sha256"], "zip content mismatch"
    res = cand.submit(name, msg)
    rec.setdefault("kaggle", []).append(res)
    (lab.APROBADOS / f"{name}.json").write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
