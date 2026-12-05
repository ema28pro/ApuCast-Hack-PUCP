"""Helper para comprimir CSVs o carpetas de pesos en .zip y generar link de descarga en Kaggle.

Evita el bug de la interfaz de Kaggle donde archivos de ~30 MB no inician descarga.

Uso rápido en una celda nueva de Kaggle:
    from utils.kaggle_download_zip import zip_and_link
    zip_and_link("/kaggle/working/v6_submission.csv")
"""

from __future__ import annotations

import zipfile
from pathlib import Path


def zip_and_link(target_path: str | Path, zip_name: str | None = None):
    """Comprime un archivo o carpeta a .zip en /kaggle/working (o carpeta actual) y devuelve FileLink."""
    target = Path(target_path)
    if not target.exists():
        raise FileNotFoundError(f"No existe: {target}")

    base_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
    out_zip = base_dir / (zip_name or f"{target.stem}.zip")

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if target.is_file():
            zf.write(target, arcname=target.name)
        else:
            for item in sorted(target.rglob("*")):
                if item.is_file():
                    zf.write(item, arcname=str(item.relative_to(target.parent)))

    size_mb = out_zip.stat().st_size / 1e6
    print(f"ZIP listo: {out_zip} ({size_mb:.2f} MB)")

    try:
        from IPython.display import FileLink

        return FileLink(out_zip.name if out_zip.parent == Path.cwd() else str(out_zip))
    except ImportError:
        return out_zip
