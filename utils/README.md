# Utilidades para Kaggle (`utils/`)

Scripts y fragmentos listos para copiar y pegar al final de cualquier notebook en Kaggle.

## 1. Descargar CSV (o carpeta de pesos) en `.zip` sin que se trabe Kaggle

```python
import zipfile
from pathlib import Path
from IPython.display import FileLink

CSV_PATH = Path("/kaggle/working/TU_ARCHIVO.csv")
ZIP_PATH = Path("/kaggle/working") / f"{CSV_PATH.stem}.zip"

with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(CSV_PATH, CSV_PATH.name)

print(f"ZIP listo: {ZIP_PATH.name} ({ZIP_PATH.stat().st_size / 1e6:.2f} MB)")
FileLink(ZIP_PATH.name)
```

*(También disponible como función en [`kaggle_download_zip.py`](kaggle_download_zip.py)).*

---

## 2. Ping detallado a Discord al terminar una corrida

> Guarda tu webhook en **Add-ons → Secrets** de Kaggle como `DISCORD_WEBHOOK_URL` (no lo subas en texto plano a GitHub).

```python
import hashlib, os, requests, pandas as pd
from pathlib import Path

WEBHOOK = os.environ.get("DISCORD_WEBHOOK_URL", "PEGA_AQUI_TU_WEBHOOK")
SUB_PATH = Path("/kaggle/working/TU_ARCHIVO.csv")

lines = ["**✅ Corrida finalizada en Kaggle**"]
if SUB_PATH.exists():
    sub = pd.read_csv(SUB_PATH)
    sha = hashlib.sha256(SUB_PATH.read_bytes()).hexdigest()[:16]
    lines.append(f"**CSV:** `{SUB_PATH.name}` ({len(sub):,} filas | nulos: `{int(sub.isna().sum().sum())}` | SHA: `{sha}...`)")
    cols = [c for c in ("RH", "T", "U", "V") if c in sub.columns]
    if cols:
        lines.append("**Medias:** " + " | ".join(f"{c} `{sub[c].mean():.2f}`" for c in cols))

r = requests.post(
    WEBHOOK,
    json={"embeds": [{"title": "🚀 Kaggle Finalizado", "description": "\n".join(lines)[:4000], "color": 3066993}]},
    timeout=15,
)
print("Discord status:", r.status_code)
```

*(También disponible como función en [`kaggle_notify.py`](kaggle_notify.py)).*
