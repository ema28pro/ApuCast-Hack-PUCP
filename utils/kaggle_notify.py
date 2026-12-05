"""Helper general para enviar notificaciones detalladas a Discord desde Kaggle o local.

Seguridad: NO escribas tu webhook en texto plano dentro de un repo público.
Pásalo por variable de entorno `DISCORD_WEBHOOK_URL`, por Kaggle Secrets, o como
argumento solo en una celda privada de Kaggle.

Uso rápido en una celda al final de Kaggle:
    from utils.kaggle_notify import notify_discord
    notify_discord(
        title="🚀 v6 Finalizado en Kaggle",
        metrics={"Backtest": "0.4695", "Épocas": 45},
        sub_path="/kaggle/working/v6_submission.csv",
        webhook_url="TU_WEBHOOK_AQUI",
    )
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import pandas as pd
import requests


def notify_discord(
    title: str = "🚀 Ejecución finalizada en Kaggle",
    metrics: dict[str, Any] | None = None,
    extra_lines: list[str] | None = None,
    sub_path: str | Path | None = None,
    webhook_url: str | None = None,
    color: int = 3066993,
) -> int:
    """Envía un embed limpio a Discord con métricas y resumen del CSV generado."""
    url = webhook_url or os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        try:
            from kaggle_secrets import UserSecretsClient

            url = UserSecretsClient().get_secret("DISCORD_WEBHOOK_URL")
        except Exception as exc:
            raise ValueError(
                "Falta webhook_url o la variable/secret DISCORD_WEBHOOK_URL."
            ) from exc

    lines: list[str] = []
    if metrics:
        for k, v in metrics.items():
            lines.append(f"**{k}:** `{v}`")

    if extra_lines:
        lines.append("")
        lines.extend(extra_lines)

    if sub_path is not None:
        p = Path(sub_path)
        if p.exists():
            sub = pd.read_csv(p)
            sha = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            nulos = int(sub.isna().sum().sum())
            lines.append(f"\n**CSV:** `{p.name}` ({len(sub):,} filas | nulos: `{nulos}` | SHA: `{sha}...`)")
            cols = [c for c in ("RH", "T", "U", "V") if c in sub.columns]
            if cols:
                means = " | ".join(f"{c} `{sub[c].mean():.2f}`" for c in cols)
                lines.append(f"**Medias:** {means}")

    payload = {
        "embeds": [
            {
                "title": title,
                "description": ("\n".join(lines) or "✅ Terminado.")[:4000],
                "color": color,
            }
        ]
    }
    resp = requests.post(url, json=payload, timeout=15)
    print(f"Discord webhook status: {resp.status_code}")
    return resp.status_code
