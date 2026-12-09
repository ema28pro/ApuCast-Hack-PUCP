"""Global experiment registry: one entry per unique configuration (deterministic hash), so nothing is run twice
by accident under another name. `check(config_json)` is called before every remote launch."""
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "experiments" / "configs.json"


def key(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def check(path, run, record=True):
    """Return {new_name: earlier_name} for configurations already registered under a different name."""
    reg = json.loads(FILE.read_text()) if FILE.exists() else {}
    conf = json.loads(Path(path).read_text())
    items = {**conf.get("candidates", {}), **conf.get("extra_kernels", {})}
    dup = {}
    for name, cfg in items.items():
        k = key(cfg)
        if k in reg and reg[k]["name"] != name:
            dup[name] = reg[k]["name"]
        reg.setdefault(k, {"name": name, "run": run, "config": cfg})
    if record:
        FILE.parent.mkdir(exist_ok=True); FILE.write_text(json.dumps(reg, indent=0))
    return dup


if __name__ == "__main__":  # backfill from earlier round configs
    for f in sys.argv[1:]:
        print(f, check(f, Path(f).stem))
