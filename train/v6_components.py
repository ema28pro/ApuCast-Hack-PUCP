"""v6 componentes livianas (CPU): memoria análoga + sesgo estático + blending simplex.

  1. AnalogMemoryBank : kNN en espacio PCA sinóptico del GFS + corrección delta.
     Recupera campos WRF reales de train parecidos al estado sinóptico del query y
     re-ancla el nivel al GFS del query: estructura fina heredada, sin sesgo estacional.
  2. StaticBias        : sesgo residual (Y - GFS_interp) por hora+píxel.
     Captura lo orográfico sistemático (lapse rates, canalizaciones de viento) gratis.
  3. fit_simplex / blend_components : mezcla por variable con pesos no negativos.

100% data oficial. Sin redes neuronales: corre en segundos/minutos en CPU.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from apucast_v4_features import (
    VARS,
    LAGS,
    CENTER_IDX,
    interpolate_gfs_to_wrf,
)

LAG_M3_IDX = LAGS.index(-3)
LAG_P3_IDX = LAGS.index(3)
PROXY_DENOM = np.array([25.36, 2.0652, 2.6776, 2.0876], dtype=np.float64)


def clip_physical(pred: np.ndarray) -> np.ndarray:
    out = pred.copy()
    out[..., 0] = np.clip(out[..., 0], 0.0, 100.0)
    return out


def evaluate_skill(pred: np.ndarray, true: np.ndarray, denom: np.ndarray) -> dict:
    rmse = np.sqrt(np.mean((pred.astype(np.float64) - true.astype(np.float64)) ** 2, axis=(0, 1, 2)))
    ratios = rmse / denom
    return {
        "score": float(1.0 - ratios.mean()),
        "skill_per_var": {v: float(1.0 - r) for v, r in zip(VARS, ratios)},
    }


def gfs_interp_chunked(W: np.ndarray, grid: torch.Tensor, chunk: int = 256) -> np.ndarray:
    """Interpolación bilineal GFS (17,13) -> WRF (70,35) para W[:, CENTER_IDX]."""
    out = []
    with torch.no_grad():
        for s in range(0, len(W), chunk):
            x = torch.from_numpy(W[s : s + chunk, CENTER_IDX])
            out.append(interpolate_gfs_to_wrf(x, grid).numpy())
    return np.concatenate(out, axis=0)


def build_synoptic_matrix(W: np.ndarray, hours: np.ndarray) -> np.ndarray:
    """Campo GFS en t + tendencias t-3->t y t->t+3 + armónicos horarios, aplanado."""
    flat_now = W[:, CENTER_IDX].reshape(len(W), -1)
    flat_past = (W[:, CENTER_IDX] - W[:, LAG_M3_IDX]).reshape(len(W), -1)
    flat_fut = (W[:, LAG_P3_IDX] - W[:, CENTER_IDX]).reshape(len(W), -1)
    ang1 = 2.0 * np.pi * hours / 24.0
    ang2 = 4.0 * np.pi * hours / 24.0
    hh = np.column_stack([np.sin(ang1), np.cos(ang1), np.sin(ang2), np.cos(ang2)]).astype(np.float32)
    return np.concatenate([flat_now, flat_past, flat_fut, hh], axis=1).astype(np.float64)


class AnalogMemoryBank:
    """Banco de memoria: kNN sobre PCA sinóptico + corrección delta al GFS del query.

    fit    : W_trn (N,12,17,13,4), Y_trn, h_trn, gf_trn (N,70,35,4)
    predict: W_q, h_q, gf_q -> (Q,70,35,4) en unidades físicas
    """

    def __init__(self, n_pca: int = 32, k: int = 16, same_hour: bool = True):
        self.n_pca = n_pca
        self.k = k
        self.same_hour = same_hour

    def fit(self, W_trn: np.ndarray, Y_trn: np.ndarray, h_trn: np.ndarray, gf_trn: np.ndarray) -> "AnalogMemoryBank":
        self.Y_trn = Y_trn.astype(np.float32)
        self.h_trn = h_trn
        self.gf_trn = gf_trn.astype(np.float32)
        self.pca = PCA(n_components=min(self.n_pca, len(W_trn), W_trn.shape[1] * W_trn.shape[2] * W_trn.shape[3] * 2 + 4), random_state=0)
        self.pca.fit(build_synoptic_matrix(W_trn, h_trn))
        Z = self._transform(W_trn, h_trn)
        self.nn = NearestNeighbors(n_neighbors=min(self.k, len(Z)))
        self.nn.fit(Z)
        if self.same_hour:
            self.allowed = {int(h): np.flatnonzero(h_trn == h) for h in np.unique(h_trn)}
        return self

    def _transform(self, W: np.ndarray, hours: np.ndarray) -> np.ndarray:
        F = build_synoptic_matrix(W, hours)
        Z = self.pca.transform(F)  # ya centrado por sklearn
        sd = np.clip(np.sqrt(self.pca.explained_variance_), 1e-6, None)
        return (Z / sd).astype(np.float64)

    def predict(self, W_q: np.ndarray, h_q: np.ndarray, gf_q: np.ndarray) -> np.ndarray:
        Z_q = self._transform(W_q, h_q)
        dist, idx = self.nn.kneighbors(Z_q)
        pred = np.zeros((len(W_q),) + self.Y_trn.shape[1:], dtype=np.float64)
        for i in range(len(W_q)):
            ids = idx[i]
            d = dist[i]
            if self.same_hour:
                cand = self.allowed[int(h_q[i])]
                mask = np.isin(ids, cand)
                if mask.sum() >= 3:
                    ids, d = ids[mask], d[mask]
            bw = max(float(d[-1]), 1e-6)  # ancho local = distancia al k-ésimo vecino
            w = np.exp(-0.5 * (d / bw) ** 2).astype(np.float64)
            w /= w.sum()
            y_analog = (w[:, None, None, None] * self.Y_trn[ids].astype(np.float64)).sum(axis=0)
            g_analog = (w[:, None, None, None] * self.gf_trn[ids].astype(np.float64)).sum(axis=0)
            pred[i] = y_analog + (gf_q[i].astype(np.float64) - g_analog)
        return clip_physical(pred.astype(np.float32))


class StaticBias:
    """Corrección estática por hora+píxel del residual (Y - GFS_interp)."""

    def fit(self, Y_trn: np.ndarray, h_trn: np.ndarray, gf_trn: np.ndarray) -> "StaticBias":
        resid = Y_trn.astype(np.float64) - gf_trn.astype(np.float64)
        self.bias = np.zeros((24,) + Y_trn.shape[1:], dtype=np.float64)
        for hh in range(24):
            m = h_trn == hh
            self.bias[hh] = resid[m].mean(axis=0) if m.any() else 0.0
        return self

    def predict(self, gf_q: np.ndarray, h_q: np.ndarray) -> np.ndarray:
        return clip_physical((gf_q.astype(np.float64) + self.bias[h_q]).astype(np.float32))


# ---------------------------------------------------------------------------
# Blending simplex por variable
# ---------------------------------------------------------------------------

def fit_simplex_weights(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pesos no negativos que suman 1 (nnls + normalización)."""
    try:
        from scipy.optimize import nnls

        w, _ = nnls(P, y, maxiter=2000)
        return (w / max(w.sum(), 1e-8)).astype(np.float64)
    except ImportError:
        m = P.shape[1]
        w = np.full(m, 1.0 / m, dtype=np.float64)
        PtP = (P.T @ P) / len(y) + 1e-3 * np.eye(m)
        Pty = (P.T @ y) / len(y)
        step = 1.0 / (np.linalg.norm(PtP, ord=2) + 1e-8)
        for _ in range(1000):
            w = w - step * (PtP @ w - Pty)
            u = np.sort(w)[::-1]
            cssv = np.cumsum(u) - 1.0
            ind = np.arange(1, m + 1)
            cond = u - cssv / ind > 0
            rho = ind[cond][-1]
            theta = cssv[cond][-1] / float(rho)
            w = np.maximum(w - theta, 0.0)
        return w


def fit_weights_all_vars(comp_cal: dict, target: np.ndarray, names: tuple) -> dict:
    """Ajusta pesos simplex por variable sobre las predicciones de calibración."""
    weights = {}
    for v_idx, v in enumerate(VARS):
        P = np.stack([comp_cal[n][..., v_idx].reshape(-1) for n in names], axis=1)
        weights[v] = {n: float(w) for n, w in zip(names, fit_simplex_weights(P, target[..., v_idx].reshape(-1)))}
    return weights


def blend_by_weights(comp_preds: dict, weights: dict, names: tuple) -> np.ndarray:
    """Mezcla por variable con los pesos dados. Devuelve (N, 70, 35, 4)."""
    sample = comp_preds[names[0]]
    out = np.zeros_like(sample, dtype=np.float32)
    for v_idx in range(4):
        acc = np.zeros(sample.shape[:3], dtype=np.float64)
        for n in names:
            w = weights[VARS[v_idx]][n]
            if w > 0.0:
                acc += w * comp_preds[n][..., v_idx].astype(np.float64)
        out[..., v_idx] = acc.astype(np.float32)
    return clip_physical(out)
