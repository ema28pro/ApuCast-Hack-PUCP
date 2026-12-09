"""AMRE engine: self-contained, unattended experiment runner (Kaggle GPU or local CPU smoke test).

Stages: screen -> confirm (all dev folds) -> random search -> ensemble weights (dev OOF only)
        -> holdout (once, finalists) -> retrain on all data -> submissions.
Everything is resumable: finished jobs are skipped, unfinished ones continue from last.pt.
Usage: python amre_train.py [--smoke] [--resume-test] [--hours H] [--out DIR]
"""
import argparse, copy, hashlib, json, math, os, random, shutil, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# __CONFIG_OVERRIDE__ (replaced by kaggle_ctl.py build)
OVERRIDE = {}

VARS = ["RH", "T", "U", "V"]
SCALE = np.array([25.360, 2.0652, 2.6776, 2.0876], np.float32)
DEV_FOLDS = {"may_a": ("2024050100", "2024051523"), "may_b": ("2024051600", "2024053123"),
             "jun_a": ("2024060100", "2024061523")}
HOLDOUT = {"holdout": ("2024061600", "2024063023")}
CHECK_FOLDS = {"apr": ("2024041600", "2024043023")}  # extra robustness check, never used to select
GAP_FOLDS = {"gap_b": ("2024050100", "2024051600", "2024053123"), "gap_c": ("2024051600", "2024060100", "2024061523")}
ALL_FOLDS = {**DEV_FOLDS, **HOLDOUT, **CHECK_FOLDS, "full": None}
Q_OFF = np.array([50, 280, 0, 0], np.float32); Q_STEP = 0.005

REGIONAL_BASE = dict(feat="ultra", lags=[-2, -1, 0], lam=1.2, days=90, hour_floor=0.4, pixel_scale=True,
                     sigma=0.3, local=0.85, sectors=[4, 3])
# strong member found by the CPU probes: regional kernel + GFS anomaly shift + derived fields + recent climatology
BEST_BASE = {**REGIONAL_BASE, "beta": 0.6, "extra": True, "base_days": 21}
BASES = {"regional": REGIONAL_BASE, "best": BEST_BASE,
         "ridge": dict(lags=[-6, -3, 0, 3], lam=0.3, kernel="both", gamma=1.0),
         "amre": dict(feat="amre", lags=[-3, 0], lam=0.3, gamma=1.0, center=True, sigma=0.3, local=0.9,
                      sectors=[4, 3], beta=0.5, extra=True),
         "eof": dict(eofmlp=True, beta=0.6, rank=100, pcs=80, recent=21, sectors=[3, 2], sigma=0.5, members=3),
         "arc": {**BEST_BASE, "kern": "arccos", "lam": 0.6}, "rec45": {**BEST_BASE, "base_days": 45},
         "mos": {**BEST_BASE, "beta": 0.4, "mos": 300.0},
         "amb": dict(feat="amre", lags=[-6, -3, 0, 3], lam=0.3, gamma=1.0, center=True, sigma=0.3, local=0.9,
                     sectors=[4, 3], beta=0.5, extra=True, base_days=30)}
BASE = dict(kind="unet", width=48, lags=[-6, -3, 0, 3], film=True, rank=0, base="clim", loss="metric",
            lr=1.5e-3, wd=0.02, epochs=60, bs=32, drop=0.05, noise=0.02, ema=0.995, clim_days=0, emb=8)
CFG = dict(
    hours=6.0, screen_fold="jun_a", top_k=5, search_trials=48, holdout_seeds=1, final_seeds=3, ckpt_minutes=5,
    patience=3,  # stop random search after this many generations without a real gain
    # The pilot showed overfitting after ~25-30 epochs: short schedules, stronger regularisation, mixup.
    candidates={
        "unet": {},  # keep unchanged: the pilot left its checkpoint to be resumed
        "coarse_ridge2": dict(kind="coarse", width=48, base="ridge", epochs=24, wd=0.08, drop=0.1, lr=1e-3),
        "unet_ridge2": dict(width=32, base="ridge", film=False, epochs=24, wd=0.08, drop=0.1, lr=1e-3),
        "coarse2": dict(kind="coarse", width=48, epochs=28, wd=0.05, drop=0.1, mixup=0.4),
        "unet2": dict(width=32, epochs=24, wd=0.05, drop=0.1, mixup=0.4),
        "unet_nofilm2": dict(film=False, epochs=28, wd=0.05, drop=0.1, mixup=0.4),
        "unet_lowrank2": dict(width=32, rank=24, epochs=28, wd=0.05, drop=0.1, mixup=0.4),
        "unet_recent2": dict(width=32, clim_days=45, epochs=24, wd=0.08, drop=0.1),
        "mlp_lowrank2": dict(kind="mlp", rank=48, drop=0.2, wd=0.08, lr=1e-3, epochs=40, mixup=0.4),
    },
    kernels={
        "kr_lin": dict(lags=[-3, 0, 3], lam=0.3, kernel="lin", gamma=1.0),
        "kr_rbf": dict(lags=[0], lam=0.1, kernel="rbf", gamma=0.2),
        "kr_rbf_t": dict(lags=[-6, -3, 0, 3], lam=0.1, kernel="rbf", gamma=0.2),
        "kr_rbf_s": dict(lags=[-3, 0, 3], lam=0.3, kernel="rbf", gamma=0.08),
        "kr_mix": dict(lags=[-6, -3, 0, 3], lam=0.3, kernel="both", gamma=1.0),
        "kr_mix_w": dict(lags=[-6, -3, 0, 3], lam=0.8, kernel="both", gamma=0.3),
        "rk_narrow": {**REGIONAL_BASE, "sigma": 0.4, "sectors": [3, 2]},
        "rk_loc100": {**REGIONAL_BASE, "sigma": 0.4, "local": 1.0, "sectors": [3, 2]},
        "rk_grid43": REGIONAL_BASE,
        "rk_grid54": {**REGIONAL_BASE, "sigma": 0.25, "local": 0.95, "sectors": [5, 4]},
        "rk_clock": {**REGIONAL_BASE, "local": 0.0, "sectors": [3, 2]},
        "rk_amre43": dict(feat="amre", lags=[-3, 0], lam=0.3, gamma=1.0, center=True, sigma=0.3, local=0.9, sectors=[4, 3]),
        "rk_amre32": dict(feat="amre", lags=[-6, -3, 0, 3], lam=0.3, gamma=1.0, center=True, sigma=0.65, local=0.7, sectors=[3, 2]),
    },
)
SPACE = dict(width=[24, 32, 48, 64], lags=[[0], [-3, 0, 3], [-6, -3, 0, 3], [-12, -6, -3, -1, 0, 1, 3, 6]],
             film=[True, False], rank=[0, 16, 48], base=["clim", "ridge", "regional"], loss=["metric", "mse", "charb"],
             lr=[4e-4, 1e-3, 1.5e-3, 2.5e-3], wd=[0.02, 0.08, 0.2], epochs=[16, 24, 32, 44], drop=[0.05, 0.15, 0.25],
             noise=[0.02, 0.06, 0.15], mixup=[0.0, 0.2, 0.4, 1.0], clim_days=[0, 45], emb=[0, 4, 8],
             kind=["unet", "coarse", "point"], layers=[3, 4, 6],
             bases=[["arc", "eof"], ["arc", "amb", "eof"], ["arc", "amb", "mos", "eof"], ["arc", "amb", "mos"]])


# ---------------------------------------------------------------- utilities
def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp"); tmp.write_text(json.dumps(obj, indent=1)); os.replace(tmp, path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safe_save(obj, path):
    """Atomic save with checksum; keeps the previous good file as .prev."""
    path = Path(path); tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp); digest = sha(tmp)
    if path.exists():
        os.replace(path, str(path) + ".prev")
        if Path(str(path) + ".sha").exists():
            os.replace(str(path) + ".sha", str(path) + ".prev.sha")
    os.replace(tmp, path); Path(str(path) + ".sha").write_text(digest)


def safe_load(path):
    for p, s in [(str(path), str(path) + ".sha"), (str(path) + ".prev", str(path) + ".prev.sha")]:
        if os.path.exists(p) and os.path.exists(s) and Path(s).read_text() == sha(p):
            return torch.load(p, map_location="cpu", weights_only=False)  # only our own files
    return None


def find(name):
    for base in [Path("/kaggle/input"), Path(__file__).resolve().parents[1] / "data" / "raw"]:
        hits = sorted(base.rglob(name)) if base.exists() else []
        if hits:
            return hits[0]
    raise FileNotFoundError(name)


def code_version():
    return sha(__file__)[:12]


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, dev):
        tr, te, st = (np.load(find(n)) for n in ["train.npz", "test.npz", "static.npz"])
        self.dev = dev
        self.t = tr["times"].astype(str); self.tte = te["times"].astype(str)
        self.n = len(self.t)
        allX = np.concatenate([tr["X"], te["X"]]); alltimes = np.concatenate([self.t, self.tte])
        assert allX.shape[1:] == (17, 13, 4) and tr["Y"].shape[1:] == (70, 35, 4) and np.isfinite(allX).all()
        self.X = torch.tensor(allX, dtype=torch.float32, device=dev)       # train rows first, then test
        self.Y = torch.tensor(tr["Y"], dtype=torch.float32, device=dev)
        self.stamp = pd.to_datetime(alltimes, format="%Y%m%d%H")
        self.pos = {k: i for i, k in enumerate(self.stamp)}
        self.hour = torch.tensor(self.stamp.hour.values.copy(), device=dev)
        a = 2 * math.pi * self.hour.float() / 24
        self.harm = torch.stack([a.sin(), a.cos(), (2 * a).sin(), (2 * a).cos()], 1)
        self.static_np = {k: st[k] for k in st.files}
        glat, glon, wlat, wlon = (st[k].astype(np.float32) for k in ["gfs_lats", "gfs_lons", "wrf_lats", "wrf_lons"])
        LAT, LON = np.meshgrid(wlat, wlon, indexing="ij")
        grid = np.stack([(LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1, (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1], -1)
        self.grid = torch.tensor(grid[None], dtype=torch.float32, device=dev)
        dem = torch.tensor(st["dem"], dtype=torch.float32, device=dev)[None, None]
        z = (dem - dem.mean()) / dem.std()
        pad = lambda x, k: F.avg_pool2d(F.pad(x, (k // 2,) * 4, mode="replicate"), k, stride=1)
        gy = torch.gradient(z, dim=2)[0] * 4; gx = torch.gradient(z, dim=3)[0] * 4
        norm = lambda v: torch.tensor((v - v.mean()) / v.std(), dtype=torch.float32, device=dev)[None, None]
        self.static = torch.cat([z, gy, gx, (z - pad(z, 5)) * 3, (z - pad(z, 15)) * 2, norm(LAT), norm(LON)], 1)

    def lag_index(self, lags):
        """(N_all, L) row index of time t+lag inside the same split; falls back to the current hour."""
        out = np.empty((len(self.stamp), len(lags)), np.int64)
        for j, k in enumerate(lags):
            for i, s in enumerate(self.stamp):
                q = self.pos.get(s + pd.Timedelta(hours=k), i)
                out[i, j] = q if (q < self.n) == (i < self.n) else i
        return torch.tensor(out, device=self.dev)

    def masks(self, fold):
        if fold == "full":
            return np.arange(self.n), np.arange(self.n, len(self.stamp))
        if fold in GAP_FOLDS:
            cut, a, b = GAP_FOLDS[fold]
            return np.where(self.t < cut)[0], np.where((self.t >= a) & (self.t <= b))[0]
        a, b = ALL_FOLDS[fold]
        return np.where(self.t < a)[0], np.where((self.t >= a) & (self.t <= b))[0]


def climatology(D, idx, clim_days):
    """Hourly climatology from training rows; optionally only the most recent clim_days."""
    if clim_days:
        last = D.stamp[idx].max()
        idx = idx[np.asarray(D.stamp[idx] > last - pd.Timedelta(days=clim_days))]
    ti = torch.tensor(idx, device=D.dev); h = D.hour[ti]
    return torch.stack([D.Y[ti[h == k]].mean(0) for k in range(24)])


# ---------------------------------------------------------------- kernel ridge (baseline, ensemble member, NN base)
def regional_fit_predict(D, fit_idx, pred_idx, c):
    """Kernel ridge with overlapping map sectors (idea from the teammate's Ultralisk v2.7, re-implemented):
    GFS predictors are weighted by distance to each sector centre; recent and same-hour samples count more."""
    dev = D.dev; ft = torch.tensor(fit_idx, device=dev); pt = torch.tensor(pred_idx, device=dev)
    li = D.lag_index(c["lags"]); L = len(c["lags"]); amre = c["feat"] == "amre"
    X = D.X
    if c.get("extra"):  # derived GFS fields: wind speed, vorticity, divergence, temperature-gradient magnitude
        T, U, V = X[..., 1], X[..., 2], X[..., 3]
        ddy = lambda f: torch.gradient(f, dim=1)[0]; ddx = lambda f: torch.gradient(f, dim=2)[0]
        X = torch.cat([X, torch.stack([(U ** 2 + V ** 2).sqrt(), ddx(V) + ddy(U), ddx(U) - ddy(V),
                                       (ddx(T) ** 2 + ddy(T) ** 2).sqrt()], -1)], -1)
    if c.get("humid"):  # dew point and vapour pressure: closer to what is conserved when air warms or cools
        RH, T = D.X[..., 0].clamp(1, 100), D.X[..., 1]
        es = 6.112 * torch.exp(17.67 * (T - 273.15) / (T - 29.65)); e = RH / 100 * es
        g = torch.log(e / 6.112)
        X = torch.cat([X, torch.stack([243.5 * g / (17.67 - g), e, e * D.X[..., 2], e * D.X[..., 3]], -1)], -1)
    if amre:
        ref = X[ft].mean(0); anom = lambda i: X[li[i]] - ref
    else:  # anomaly against the hourly GFS climatology of the training rows
        gc = torch.stack([X[ft[D.hour[ft] == k]].mean(0) for k in range(24)]); anom = lambda i: X[li[i]] - gc[D.hour[li[i]]]
    sd = X[ft].std((0, 1, 2)); nc = X.shape[-1]

    def feats(i):
        a = (anom(i) / sd).reshape(len(i), L, -1)
        if amre:
            return a.flatten(1)
        parts = [a[:, c.get("cur", L - 1)], a.mean(1), 0.5 * (a[:, -1] - a[:, 0])]
        if c.get("slow"):  # mean state over earlier hours (synoptic memory)
            si = D.lag_index(c["slow"])
            parts.append(((X[si[i]] - gc[D.hour[si[i]]]) / sd).mean(1).reshape(len(i), -1))
        if c.get("init"):  # every WRF day restarts from the 00 UTC GFS state: give the kernel that state
            day0 = torch.tensor([D.pos.get(x.normalize(), k) for k, x in enumerate(D.stamp)], device=dev)[i]
            parts.append(((X[day0] - gc[D.hour[day0]]) / sd).reshape(len(i), -1) * c["init"])
        return torch.cat(parts, 1)

    Ftr, Fva = feats(ft), feats(pt)
    if not amre:
        m = Ftr.mean(0); v = Ftr.std(0, unbiased=False).clamp_min(0.15); Ftr, Fva = (Ftr - m) / v, (Fva - m) / v

    def kernels(a, b):  # returns K(train, train), K(pred, train)
        if amre:
            ext = lambda x, i: torch.cat([x.double() / math.sqrt(x.shape[1]), 0.3 * D.harm[i].double()], 1)
            a, b = ext(a, ft), ext(b, pt)
        else:
            a, b = a.double(), b.double()
        d2 = lambda u, v: (u.pow(2).sum(1)[:, None] + v.pow(2).sum(1)[None] - 2 * u @ v.T).clamp_min(0)
        if amre:
            dt = d2(a, a); med = dt.median(); sc = a.pow(2).sum(1).mean(); g = c.get("gamma", 1.0)
            return (0.5 * a @ a.T / sc + 0.5 * torch.exp(-g * dt / med),
                    0.5 * b @ a.T / sc + 0.5 * torch.exp(-g * d2(b, a) / med))
        n = a.shape[1]
        kind = c.get("kern", "ultra")
        if kind == "matern":
            def k(u):
                r = (d2(u, a) / n).sqrt() * math.sqrt(3) / c.get("ell", 2.0)
                return 0.5 * u @ a.T / n + 0.5 * (1 + r) * torch.exp(-r)
            return k(a), k(b)
        if kind == "arccos":  # infinite-width ReLU network kernel
            def k(u):
                kuv = u @ a.T / n + 1.0; ku = u.pow(2).sum(1) / n + 1.0; ka = a.pow(2).sum(1) / n + 1.0
                for _ in range(c.get("depth", 2)):
                    norm = (ku[:, None] * ka[None]).sqrt(); th = torch.acos((kuv / norm).clamp(-1, 1))
                    kuv = norm / math.pi * (torch.sin(th) + (math.pi - th) * torch.cos(th)) + 0.1
                    ku = ku + 0.1; ka = ka + 0.1
                return kuv / 2
            return k(a), k(b)
        k = lambda u: 0.5 * (u @ a.T / n) + 0.25 * (u @ a.T / n).pow(2) + 0.25 * torch.exp(-d2(u, a) / n / 2)
        return k(a), k(b)

    if c.get("chan"):  # relative importance of each GFS variable in the similarity
        cw = torch.tensor(c["chan"], dtype=torch.float32, device=dev).repeat(Ftr.shape[1] // nc)
        Ftr, Fva = Ftr * cw, Fva * cw
    C = climatology(D, fit_idx, c.get("base_days", 0)); R = D.Y[ft] - C[D.hour[ft]]
    shift = 0
    if c.get("beta"):  # shrink towards climatology plus a fraction of the interpolated GFS anomaly
        raw = D.X.permute(0, 3, 1, 2)
        I = lambda i: F.grid_sample(raw[i], D.grid.expand(len(i), -1, -1, -1), align_corners=True).permute(0, 2, 3, 1)
        Itr = I(ft); Ic = torch.stack([Itr[D.hour[ft] == k].mean(0) for k in range(24)])
        R = R - c["beta"] * (Itr - Ic[D.hour[ft]]); shift = c["beta"] * (I(pt) - Ic[D.hour[pt]])
    scale = R.std(0).clamp_min(1e-6) if c.get("pixel_scale") else torch.ones((), device=dev)
    R = (R / scale).reshape(len(ft), 2450, 4).double()
    if c.get("mos"):  # per-pixel ridge on the local interpolated GFS (a learned, terrain-specific beta)
        raw = D.X.permute(0, 3, 1, 2)
        grid_at = lambda i: F.grid_sample(raw[i], D.grid.expand(len(i), -1, -1, -1), align_corners=True).permute(0, 2, 3, 1)

        def local(i, mean):
            z = torch.cat([grid_at(li[i][:, j]) for j in range(L)], -1) - mean[D.hour[i]]
            return z.reshape(len(i), 2450, -1).permute(1, 0, 2).double()  # (pixel, sample, feature)

        stack_tr = torch.cat([grid_at(li[ft][:, j]) for j in range(L)], -1)
        mean = torch.stack([stack_tr[D.hour[ft] == k].mean(0) for k in range(24)])
        A_, B_ = local(ft, mean), local(pt, mean)
        spread = A_.std((0, 1)).clamp_min(1e-6); A_, B_ = A_ / spread, B_ / spread
        G_ = A_.transpose(1, 2) @ A_ + c["mos"] * torch.eye(A_.shape[2], device=dev, dtype=torch.float64)
        coef = torch.linalg.solve(G_, A_.transpose(1, 2) @ R.permute(1, 0, 2))
        R = R - (A_ @ coef).permute(1, 0, 2).float()
        shift = shift + (B_ @ coef).permute(1, 0, 2).float().reshape(len(pt), 70, 35, 4)
    days = torch.tensor(D.stamp[fit_idx].values.astype("datetime64[h]").astype(np.int64) / 24.0, device=dev)
    age = days.max() - days + 1
    reg = c["lam"] * (torch.exp(age / c["days"]) if c.get("days") else torch.ones_like(age))
    if c.get("iw"):  # favour training days whose large-scale weather resembles the period to be predicted (inputs only)
        di = D.lag_index([-12, -9, -6, -3, 0, 3, 6, 9, 12])
        day = lambda i: D.X[di[i]].mean((1, 2, 3))
        a_, b_ = day(ft), day(pt)
        m_, s_ = a_.mean(0), a_.std(0).clamp_min(1e-6); a_, b_ = (a_ - m_) / s_, (b_ - m_) / s_
        sim = torch.exp(-torch.cdist(a_, b_).pow(2) / (2 * c.get("iw_width", 1.0) ** 2)).mean(1)
        sim = (sim / sim.mean()).clamp(0.05, 20).double()
        reg = reg / sim ** c["iw"]
    for hr, factor in c.get("hour_penalty", []):  # [[hour, factor]]: down-weight (large factor = ignore) restart hours
        reg = torch.where(D.hour[ft] == hr, reg * factor, reg)
    floor = c.get("hour_floor")

    def hk(i, j):
        if floor is None:
            return 1.0
        return floor + (1 - floor) * (1 + torch.cos((D.hour[i][:, None] - D.hour[j][None]).double() * math.pi / 12)) / 2

    Ck, Cq = hk(ft, ft), hk(pt, ft)

    def solve(K, Q, T):
        K = (K + K.T) / 2; K.diagonal().add_(reg)
        mean = T.mean(0) if c.get("center") else 0
        return Q @ torch.cholesky_solve(T - mean, torch.linalg.cholesky(K)) + mean

    G, Q = kernels(Ftr, Fva)
    st = D.static_np
    glat, glon, wlat, wlon = (st[k].astype(np.float32) for k in ["gfs_lats", "gfs_lons", "wrf_lats", "wrf_lons"])
    gy, gx = np.meshgrid(glat, glon, indexing="ij"); fy, fx = (a.ravel() for a in np.meshgrid(wlat, wlon, indexing="ij"))
    ny, nx = c.get("sectors", (3, 2)); reps = Ftr.shape[1] // (17 * 13 * nc); loc = c["local"]
    P = torch.zeros((len(pt), 2450, 4), dtype=torch.float64, device=dev); total = np.zeros(2450)
    for cy in np.linspace(wlat[0], wlat[-1], ny):
        for cx in np.linspace(wlon[0], wlon[-1], nx):
            w = np.exp(-0.5 * ((gy - cy) ** 2 + (gx - cx) ** 2) / c["sigma"] ** 2); w = np.sqrt(w / w.mean())
            w = torch.tensor(np.tile(np.repeat(w.ravel(), nc), reps), dtype=torch.float32, device=dev)
            Kl, Ql = kernels(Ftr * w, Fva * w)
            blend = (np.maximum(1 - np.abs(fy - cy) / ((wlat[-1] - wlat[0]) / (ny - 1)), 0)
                     * np.maximum(1 - np.abs(fx - cx) / ((wlon[-1] - wlon[0]) / (nx - 1)), 0))
            ids = np.flatnonzero(blend > 1e-6); b = torch.tensor(blend[ids], device=dev); ti = torch.tensor(ids, device=dev)
            T_ = R[:, ti].reshape(len(ft), -1)
            for _ in range(c.get("adapt_iters", 1) if c.get("adapt") else 0):
                K_ = ((1 - loc) * G + loc * Kl) * Ck; K_ = (K_ + K_.T) / 2; K_.diagonal().add_(reg)
                dual = torch.cholesky_solve(T_ - (T_.mean(0) if c.get("center") else 0), torch.linalg.cholesky(K_))
                grad = (Ftr * w).double().T @ dual
                rel = grad.pow(2).sum(1).float(); rel = (rel / rel.mean()).clamp(1e-3, 1e3) ** c["adapt"]
                w = w * (rel / rel.pow(2).mean().sqrt())
                Kl, Ql = kernels(Ftr * w, Fva * w)
            p = solve(((1 - loc) * G + loc * Kl) * Ck, ((1 - loc) * Q + loc * Ql) * Cq, T_)
            P[:, ti] += p.reshape(len(pt), len(ids), 4) * b[None, :, None]; total[ids] += blend[ids]
    P /= torch.tensor(total, device=dev)[None, :, None]
    P = P.float().reshape(len(pt), 70, 35, 4) * scale + C[D.hour[pt]] + shift
    P[..., 0].clamp_(0, 100)
    return P


def eof_mlp_fit_predict(D, fit_idx, pred_idx, c):
    """Small MLP ensemble from principal components of the GFS history to principal components of the WRF anomaly
    (relative to climatology plus a share of the local GFS anomaly). Optionally one model per map sector, whose
    inputs are weighted towards the sector. A different inductive bias from the kernels, so different errors."""
    dev = D.dev; ft = torch.tensor(fit_idx, device=dev); pt = torch.tensor(pred_idx, device=dev)
    li = D.lag_index(c.get("lags", [-6, -3, 0, 3])); X = D.X
    if c.get("extra"):
        T, U, V = X[..., 1], X[..., 2], X[..., 3]
        ddy = lambda f: torch.gradient(f, dim=1)[0]; ddx = lambda f: torch.gradient(f, dim=2)[0]
        X = torch.cat([X, torch.stack([(U ** 2 + V ** 2).sqrt(), ddx(V) + ddy(U), ddx(U) - ddy(V),
                                       (ddx(T) ** 2 + ddy(T) ** 2).sqrt()], -1)], -1)
    nc = X.shape[-1]; sd = X[ft].std((0, 1, 2))
    gc = torch.stack([X[ft[D.hour[ft] == k]].mean(0) for k in range(24)])
    An = (X - gc[D.hour]) / sd
    parts = [An[li[:, j]] for j in range(li.shape[1])]
    if c.get("init", True):
        day0 = torch.tensor([D.pos.get(x.normalize(), k) for k, x in enumerate(D.stamp)], device=dev)
        parts.append(An[day0])
    stack_ = torch.stack(parts, 1)                                        # (N, P, 17, 13, C)

    recent = c.get("recent", 21)
    C = climatology(D, fit_idx, recent)
    raw = D.X.permute(0, 3, 1, 2)
    I = torch.cat([F.grid_sample(raw[i:i + 512], D.grid.expand(len(raw[i:i + 512]), -1, -1, -1), align_corners=True)
                   for i in range(0, len(raw), 512)]).permute(0, 2, 3, 1)
    Ic = torch.stack([I[ft[D.hour[ft] == k]].mean(0) for k in range(24)])
    base = C[D.hour] + c.get("beta", 0.6) * (I - Ic[D.hour])
    scale = torch.tensor(SCALE, device=dev)
    R = ((D.Y[ft] - base[ft]) / scale).reshape(len(ft), 2450, 4)

    def inputs(weight):
        if c.get("raw") and weight is not None:  # no compression: the raw GFS patch around the sector
            mask = (weight > c.get("patch", 0.35)).flatten()
            Z = (stack_.flatten(2, 3)[:, :, mask] * weight.flatten()[mask][None, None, :, None]).reshape(len(stack_), -1)
            Z = (Z - Z[ft].mean(0)) / (Z[ft].std(0) + 1e-6)
            return torch.cat([Z, D.harm, D.hour[:, None] / 6.0], 1)
        Z = stack_ if weight is None else stack_ * weight[None, None, :, :, None]
        Z = Z.reshape(len(stack_), -1)
        mu = Z[ft].mean(0)
        _, _, V = torch.pca_lowrank(Z[ft] - mu, q=c.get("pcs", 120), center=False, niter=4)
        Z = (Z - mu) @ V; Z = Z / Z[ft].std(0)[0]
        return torch.cat([Z, D.harm, D.hour[:, None] / 6.0], 1)

    def fit(Z, T, rank):
        m = T.mean(0)
        _, _, V = torch.pca_lowrank(T - m, q=min(rank, len(T) - 1, T.shape[1]), center=False, niter=4)
        Y_ = (T - m) @ V
        Zt, Zp = Z[ft], Z[pt]; mu, s_ = Zt.mean(0), Zt.std(0) + 1e-6; Zt, Zp = (Zt - mu) / s_, (Zp - mu) / s_
        w, dr, ep, bs = c.get("width", 384), c.get("drop", 0.3), c.get("epochs", 60), 64
        out = 0
        for seed in range(c.get("members", 8)):
            torch.manual_seed(seed)
            layers = [nn.Linear(Zt.shape[1], w), nn.GELU(), nn.Dropout(dr)]
            for _ in range(c.get("depth", 2) - 1):
                layers += [nn.Linear(w, w), nn.GELU(), nn.Dropout(dr)]
            net = nn.Sequential(*layers, nn.Linear(w, V.shape[1])).to(dev)
            skip = nn.Linear(Zt.shape[1], V.shape[1]).to(dev); nn.init.zeros_(skip.weight)
            params = [*net.parameters(), *skip.parameters()]
            opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=c.get("wd", 0.1))
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, c.get("lr", 1.5e-3), total_steps=ep * math.ceil(len(Zt) / bs))
            for _ in range(ep):
                for b in torch.randperm(len(Zt)).to(dev).split(bs):
                    loss = (net(Zt[b]) + skip(Zt[b]) - Y_[b]).pow(2).sum(1).mean() / 100
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
            net.eval()
            with torch.no_grad():
                out = out + net(Zp) + skip(Zp)
        return (out / c.get("members", 8)) @ V.T + m

    if "sectors" not in c:
        P = fit(inputs(None), R.reshape(len(ft), -1), c.get("rank", 150)).reshape(len(pt), 2450, 4)
    else:
        st = D.static_np
        glat, glon, wlat, wlon = (st[k].astype(np.float32) for k in ["gfs_lats", "gfs_lons", "wrf_lats", "wrf_lons"])
        gy, gx = np.meshgrid(glat, glon, indexing="ij"); fy, fx = (a.ravel() for a in np.meshgrid(wlat, wlon, indexing="ij"))
        ny, nx = c["sectors"]; P = torch.zeros((len(pt), 2450, 4), device=dev); total = np.zeros(2450)
        for cy in np.linspace(wlat[0], wlat[-1], ny):
            for cx in np.linspace(wlon[0], wlon[-1], nx):
                w_ = np.exp(-0.5 * ((gy - cy) ** 2 + (gx - cx) ** 2) / c.get("sigma", 0.5) ** 2)
                blend = (np.maximum(1 - np.abs(fy - cy) / ((wlat[-1] - wlat[0]) / (ny - 1)), 0)
                         * np.maximum(1 - np.abs(fx - cx) / ((wlon[-1] - wlon[0]) / (nx - 1)), 0))
                ids = np.flatnonzero(blend > 1e-6); ti = torch.tensor(ids, device=dev)
                b = torch.tensor(blend[ids], dtype=torch.float32, device=dev)
                q = fit(inputs(torch.tensor(w_, dtype=torch.float32, device=dev)), R[:, ti].reshape(len(ft), -1), c.get("rank", 100))
                P[:, ti] += q.reshape(len(pt), len(ids), 4) * b[None, :, None]; total[ids] += blend[ids]
        P /= torch.tensor(total, dtype=torch.float32, device=dev)[None, :, None]
    P = P.reshape(len(pt), 70, 35, 4) * scale + base[pt]
    P[..., 0].clamp_(0, 100)
    return P


def kernel_fit_predict(D, fit_idx, pred_idx, cfg):
    if cfg.get("eofmlp"):
        return eof_mlp_fit_predict(D, fit_idx, pred_idx, cfg)
    if "sigma" in cfg:
        return regional_fit_predict(D, fit_idx, pred_idx, cfg)
    li = D.lag_index(cfg["lags"]); ft = torch.tensor(fit_idx, device=D.dev); pt = torch.tensor(pred_idx, device=D.dev)
    mu = D.X[ft].mean(0); sd = D.X[ft].std((0, 1, 2))

    def feats(i):
        z = ((D.X[li[i]] - mu) / sd).reshape(len(i), -1).double()
        return torch.cat([z / math.sqrt(z.shape[1]), 0.3 * D.harm[i].double()], 1)

    A, B = feats(ft), feats(pt)
    K, Kp = A @ A.T, B @ A.T
    if cfg["kernel"] != "lin":
        d2 = lambda u, v: (u.pow(2).sum(1)[:, None] + v.pow(2).sum(1)[None] - 2 * u @ v.T).clamp_min(0)
        d_fit = d2(A, A); g = cfg["gamma"] / d_fit.median()
        E, Ep = torch.exp(-g * d_fit), torch.exp(-g * d2(B, A))
        if cfg["kernel"] == "rbf":
            K, Kp = E, Ep
        else:
            s = K.diagonal().mean(); K = 0.5 * K / s + 0.5 * E; Kp = 0.5 * Kp / s + 0.5 * Ep
    C = climatology(D, fit_idx, 0)
    R = (D.Y[ft] - C[D.hour[ft]]).reshape(len(ft), -1).double(); m = R.mean(0)
    K.diagonal().add_(cfg["lam"])
    alpha = torch.linalg.solve(K, R - m)
    P = (Kp @ alpha + m).float().reshape(len(pt), 70, 35, 4) + C[D.hour[pt]]
    P[..., 0].clamp_(0, 100)
    return P


def ridge_base(D, fold, cache_dir, kind="ridge", blocks=6):
    """Ridge prediction for every row; training rows are out-of-block so the NN sees honest residuals."""
    f = cache_dir / f"{kind}_{fold}.pt"
    got = safe_load(f)
    if got is not None:
        return got.to(D.dev)
    cfg = BASES[kind]
    trn, val = D.masks(fold)
    out = torch.zeros((len(D.stamp), 70, 35, 4), device=D.dev)
    out[val] = kernel_fit_predict(D, trn, val, cfg)
    for part in np.array_split(trn, blocks):
        out[part] = kernel_fit_predict(D, np.setdiff1d(trn, part), part, cfg)
    safe_save(out.cpu(), f)
    return out


# ---------------------------------------------------------------- networks
class Block(nn.Module):
    def __init__(self, i, o, drop):
        super().__init__()
        self.n1 = nn.GroupNorm(8 if i % 8 == 0 else 1, i); self.c1 = nn.Conv2d(i, o, 3, padding=1, padding_mode="replicate")
        self.n2 = nn.GroupNorm(8, o); self.c2 = nn.Conv2d(o, o, 3, padding=1, padding_mode="replicate")
        self.drop = nn.Dropout2d(drop); self.skip = nn.Identity() if i == o else nn.Conv2d(i, o, 1)

    def forward(self, x, film=None):
        y = self.c1(F.gelu(self.n1(x))); y = self.n2(y)
        if film is not None:
            g, b = film.chunk(2, 1); y = y * (1 + g[..., None, None]) + b[..., None, None]
        return self.skip(x) + self.c2(self.drop(F.gelu(y)))


class Net(nn.Module):
    def __init__(self, c, n_static, grid):
        super().__init__()
        self.c = c; self.register_buffer("grid", grid)
        nl = len(c["lags"]); w = c["width"]; dr = c["drop"]; kind = c["kind"]
        self.emb = nn.Parameter(torch.zeros(1, c["emb"], 70, 35))
        self.k = len(c["bases"]) if c["base"] == "fusion" else 0
        extra = n_static + c["emb"] + 4 + (4 * self.k if self.k else 4 if c["base"] != "clim" else 0)
        gdim = nl * 4 * 17 * 13 + 4
        need_g = c["film"] or c["rank"] > 0 or kind == "mlp"
        if need_g:
            self.glob = nn.Sequential(nn.Linear(gdim, 192), nn.GELU(), nn.Dropout(max(dr, 0.1)), nn.Linear(192, 128), nn.GELU())
        if c["rank"] > 0 or kind == "mlp":
            self.code = nn.Linear(128, max(c["rank"], 16)); self.basis = nn.Linear(max(c["rank"], 16), 4 * 70 * 35)
            nn.init.zeros_(self.basis.bias); nn.init.normal_(self.basis.weight, std=1e-3)
        if kind == "unet":
            ch = [w, w * 2, w * 3]
            self.stem = nn.Conv2d(nl * 4 + extra, w, 3, padding=1, padding_mode="replicate")
            self.d = nn.ModuleList([Block(w, w, dr), Block(w, ch[1], dr), Block(ch[1], ch[2], dr)])
            self.mid = Block(ch[2], ch[2], dr)
            self.u = nn.ModuleList([Block(ch[2] + ch[1], ch[1], dr), Block(ch[1] + w, w, dr)])
            self.films = nn.ModuleList([nn.Linear(128, 2 * k) for k in [ch[2], ch[1], w]]) if c["film"] else None
        elif kind == "coarse":
            self.stem = nn.Conv2d(nl * 4 + 4, w, 3, padding=1, padding_mode="replicate")
            self.d = nn.ModuleList([Block(w, w, dr) for _ in range(3)])
            self.u = nn.ModuleList([Block(w + extra + nl * 4, w, dr), Block(w, w, dr), Block(w, w, dr)])
            self.films = nn.ModuleList([nn.Linear(128, 2 * w) for _ in range(3)]) if c["film"] else None
        if kind == "point":  # the same small network at every pixel, conditioned on a code of the whole GFS field
            self.stem = nn.Conv2d(nl * 4 + extra + 16, w, 1)
            self.d = nn.ModuleList([nn.Sequential(nn.GroupNorm(8, w), nn.GELU(), nn.Conv2d(w, w, 1), nn.GELU(),
                                                  nn.Dropout(dr), nn.Conv2d(w, w, 1)) for _ in range(c.get("layers", 4))])
            self.films = nn.ModuleList([nn.Linear(128, 2 * w) for _ in self.d]) if c["film"] else None
        if kind != "mlp":
            self.out_norm = nn.GroupNorm(8, w); self.out = nn.Conv2d(w, 4 + 4 * self.k, 1)
            nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, g, static, harm, base):
        # g: (B, L*4, 17, 13) normalised GFS; static: (1,S,70,35); harm: (B,4); base: (B,4,70,35) or None
        B = g.shape[0]; c = self.c; kind = c["kind"]
        z = self.glob(torch.cat([g.flatten(1), harm], 1)) if hasattr(self, "glob") else None
        low = self.basis(self.code(z)).view(B, 4, 70, 35) if hasattr(self, "basis") else 0
        if kind == "mlp":
            return low
        hm = harm[..., None, None]
        ex = [static.expand(B, -1, -1, -1), self.emb.expand(B, -1, -1, -1), hm.expand(B, 4, 70, 35)]
        if base is not None:
            ex.append(base)
        up = F.grid_sample(g, self.grid.expand(B, -1, -1, -1), align_corners=True, padding_mode="border")
        film = lambda i: self.films[i](z) if self.films is not None else None
        if kind == "point":
            xy = static[:, 5:7]  # normalised latitude and longitude
            four = torch.cat([f(xy * k) for k in (1.5, 3.0, 6.0, 12.0) for f in (torch.sin, torch.cos)], 1)
            x = self.stem(torch.cat([up, four.expand(B, -1, -1, -1)] + ex, 1))
            for i, blk in enumerate(self.d):
                y = blk(x)
                if self.films is not None:
                    g_, b_ = self.films[i](z).chunk(2, 1); y = y * (1 + g_[..., None, None]) + b_[..., None, None]
                x = x + y
        elif kind == "unet":
            x = self.stem(torch.cat([up] + ex, 1))
            s0 = self.d[0](x)
            s1 = self.d[1](F.avg_pool2d(s0, 2, ceil_mode=True))
            x = self.d[2](F.avg_pool2d(s1, 2, ceil_mode=True))
            x = self.mid(x, film(0))
            x = self.u[0](torch.cat([F.interpolate(x, s1.shape[-2:], mode="bilinear", align_corners=False), s1], 1), film(1))
            x = self.u[1](torch.cat([F.interpolate(x, s0.shape[-2:], mode="bilinear", align_corners=False), s0], 1), film(2))
        else:
            x = self.stem(torch.cat([g, hm.expand(B, 4, 17, 13)], 1))
            for blk in self.d:
                x = blk(x)
            x = F.grid_sample(x.float(), self.grid.expand(B, -1, -1, -1), align_corners=True, padding_mode="border")
            x = torch.cat([x, up] + ex, 1)
            for i, blk in enumerate(self.u):
                x = blk(x, film(i))
        out = self.out(F.gelu(self.out_norm(x)))
        if self.k and torch.is_tensor(low):  # the low-rank head only corrects the four physical channels
            low = F.pad(low, (0, 0, 0, 0, 0, 4 * self.k))
        return out + low


# ---------------------------------------------------------------- one training job
def run_job(D, job, state, deadline, stop_after=None):
    """Train job = {id, name, cfg, fold, seed}. Returns 'done' or 'partial'."""
    jid, c, fold, seed = job["id"], job["cfg"], job["fold"], job["seed"]
    res_file = state / "jobs" / f"{jid}.json"
    if res_file.exists():
        return "done"
    dev = D.dev; torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    trn, val = D.masks(fold); is_kernel = job["name"] in job.get("kernel_names", [])
    t0 = time.time()
    if is_kernel:
        pred = kernel_fit_predict(D, trn, val, c)
        finish(D, job, state, pred.cpu().numpy(), val, {"seconds": time.time() - t0, "epochs": 0}, res_file)
        return "done"
    li = D.lag_index(c["lags"]); ti = torch.tensor(trn, device=dev)
    mu = D.X[ti].mean((0, 1, 2)); sd = D.X[ti].std((0, 1, 2))
    clim = climatology(D, trn, c["clim_days"]); scale = torch.tensor(SCALE, device=dev)
    K = len(c["bases"]) if c["base"] == "fusion" else 0
    if K:
        rb = torch.stack([ridge_base(D, fold, state / "cache", b) for b in c["bases"]], -1)   # (n,70,35,4,K)
    else:
        rb = ridge_base(D, fold, state / "cache", c["base"]) if c["base"] != "clim" else None
    if rb is not None:
        centre = rb[ti].mean(-1) if K else rb[ti]
        asd = (D.Y[ti] - centre).std((0, 1, 2)); r_sd = (D.Y[ti] - clim[D.hour[ti]]).std((0, 1, 2))
    else:
        asd = (D.Y[ti] - clim[D.hour[ti]]).std((0, 1, 2)); r_sd = None

    def batch(i):
        g = ((D.X[li[i]] - mu) / sd).permute(0, 1, 4, 2, 3).flatten(1, 2)
        if rb is None:
            base, extra = clim[D.hour[i]], None
        else:
            base = rb[i]
            if K:
                extra = ((base - clim[D.hour[i]][..., None]) / r_sd[:, None]).flatten(3).permute(0, 3, 1, 2)
            else:
                extra = ((base - clim[D.hour[i]]) / r_sd).permute(0, 3, 1, 2)
        return g, D.harm[i], base, extra

    def compose(out, base):  # network output (B, C, 70, 35) -> physical prediction
        o = out.float().permute(0, 2, 3, 1)
        if not K:
            return base + o * asd
        gate = torch.softmax(o[..., 4:].reshape(*o.shape[:3], 4, K), -1)  # mixture of experts per pixel and variable
        return (gate * base).sum(-1) + o[..., :4] * asd

    net = Net(c, D.static.shape[1], D.grid).to(dev)
    ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["wd"])
    steps = math.ceil(len(trn) / c["bs"])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, c["lr"], total_steps=c["epochs"] * steps, pct_start=0.15)
    amp = dev.type == "cuda"; scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if c.get("drop_hours"):
        trn = trn[~np.isin(D.stamp[trn].hour, c["drop_hours"])]; steps = math.ceil(len(trn) / c["bs"])
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, c["lr"], total_steps=c["epochs"] * steps, pct_start=0.15)
    ck = state / "ckpt" / jid; ck.mkdir(parents=True, exist_ok=True)
    start, best, hist, used, it = 0, -1e9, [], 0.0, 0
    saved = safe_load(ck / "last.pt")
    if saved is not None and saved["config"] == c:
        net.load_state_dict(saved["model"]); ema.load_state_dict(saved["ema"]); opt.load_state_dict(saved["optimizer"])
        sch.load_state_dict(saved["scheduler"]); scaler.load_state_dict(saved["scaler"])
        start, best, hist, used, it = (saved[k] for k in ["epoch", "best", "history", "seconds", "iter"])
        torch.set_rng_state(saved["rng"]["torch"])
        if amp:
            torch.cuda.set_rng_state(saved["rng"]["cuda"], dev)
        log(jid, "resumed at epoch", start)
        with open(state / "resumed.txt", "a") as f:
            f.write(f"{jid} epoch {start} from_code {saved['code_version']}\n")
    norm = {"mu": mu.cpu(), "sd": sd.cpu(), "clim": clim.cpu(), "asd": asd.cpu(), "r_sd": None if r_sd is None else r_sd.cpu()}

    @torch.no_grad()
    def predict(model, idx):
        out = []
        for s in range(0, len(idx), 128):
            i = torch.tensor(idx[s:s + 128], device=dev); g, hm, base, extra = batch(i)
            p = compose(model(g, D.static, hm, extra), base)
            p[..., 0].clamp_(0, 100); out.append(p.cpu())
        return torch.cat(out).numpy()

    ev = val[D.stamp[val].hour % 3 == 0] if fold != "full" else None
    truth = D.Y[ev].cpu().numpy() if ev is not None else None
    last_save = time.time(); epoch_time = 0.0
    for ep in range(start, c["epochs"]):
        e0 = time.time(); net.train()
        rs = np.random.RandomState(seed * 1000 + ep); order = trn[rs.permutation(len(trn))]
        for s in range(0, len(order), c["bs"]):
            i = torch.tensor(order[s:s + c["bs"]], device=dev); g, hm, base, extra = batch(i)
            if c["noise"]:
                g = g + c["noise"] * torch.randn_like(g)
            target = D.Y[i]
            if c.get("mixup"):
                lam = float(rs.beta(c["mixup"], c["mixup"])); perm = torch.randperm(len(i)).to(dev)
                mix = lambda v: None if v is None else lam * v + (1 - lam) * v[perm]
                g, hm, base, extra, target = map(mix, (g, hm, base, extra, target))
            with torch.autocast(dev.type, enabled=amp):
                out = net(g, D.static, hm, extra)
            err = (compose(out, base) - target) / scale
            if c["loss"] == "mse":
                loss = err.pow(2).mean()
            elif c["loss"] == "charb":
                loss = (err.pow(2) + 0.04).sqrt().mean()
            else:
                loss = (err.pow(2).mean((0, 1, 2)) + 1e-6).sqrt().mean()
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
            it += 1; d = min(c["ema"], it / (it + 10))
            with torch.no_grad():
                for a, b in zip(ema.parameters(), net.parameters()):
                    a.lerp_(b, 1 - d)
        if ev is not None and (ep % 2 == 1 or ep == c["epochs"] - 1):
            r = np.sqrt(((predict(ema, ev) - truth) ** 2).mean((0, 1, 2), dtype=np.float64))
            sc = float(1 - (r / SCALE).mean()); hist.append([ep + 1, round(sc, 5)])
            if sc > best:
                best = sc
                safe_save({"ema": ema.state_dict(), "config": c, "norm": norm, "epoch": ep + 1, "score": sc, "id": jid}, ck / "best.pt")
        epoch_time = time.time() - e0; used += epoch_time
        stopping = time.time() + epoch_time * 1.5 > deadline or (stop_after is not None and ep + 1 >= stop_after)
        if stopping or time.time() - last_save > CFG["ckpt_minutes"] * 60:
            safe_save({"model": net.state_dict(), "ema": ema.state_dict(), "optimizer": opt.state_dict(),
                       "scheduler": sch.state_dict(), "scaler": scaler.state_dict(), "epoch": ep + 1, "iter": it,
                       "best": best, "history": hist, "seconds": used, "config": c, "norm": norm, "id": jid,
                       "code_version": code_version(),
                       "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(dev) if amp else None}},
                      ck / "last.pt")
            last_save = time.time()
        if stopping and ep + 1 < c["epochs"]:
            log(jid, f"paused at epoch {ep + 1}/{c['epochs']}")
            return "partial"
    pred = predict(ema, val)
    final = {"ema": ema.state_dict(), "config": c, "norm": norm, "id": jid, "code_version": code_version()}
    if fold == "full" and rb is not None:
        final["ridge_note"] = "base=ridge: refit with kernel_fit_predict on all training rows"
    safe_save(final, ck / "model.pt")
    for f in ck.glob("last.pt*"):
        f.unlink()
    finish(D, job, state, pred, val, {"seconds": used, "epochs": c["epochs"], "best": best, "history": hist}, res_file)
    return "done"


def finish(D, job, state, pred, val, info, res_file):
    ev = np.asarray(D.stamp[val].hour % 3 == 0)
    pred = pred[ev]
    q = np.clip(np.round((pred - Q_OFF) / Q_STEP), -32767, 32767).astype(np.int16)
    np.savez_compressed(state / "oof" / f"{job['id']}.npz", q=q)
    res = {**{k: job[k] for k in ["id", "name", "cfg", "fold", "seed"]}, **info}
    if job["fold"] != "full":
        r = np.sqrt(((pred - D.Y[val[ev]].cpu().numpy()) ** 2).mean((0, 1, 2), dtype=np.float64))
        res["score"] = float(1 - (r / SCALE).mean()); res["rmse"] = dict(zip(VARS, np.round(r, 4).tolist()))
    write_json(res_file, res)
    log("DONE", job["id"], round(res.get("score", float("nan")), 4), res.get("rmse", ""), f"{info['seconds']:.0f}s")


# ---------------------------------------------------------------- worker / scheduling
def worker(state, gpu, deadline):
    dev = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    D = Data(dev)
    for job in json.loads((state / "queue.json").read_text()):
        lock = state / "locks" / job["id"]
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        if (state / "jobs" / f"{job['id']}.json").exists():
            continue
        if time.time() + job.get("estimate", 60) > deadline and job.get("optional"):
            continue
        if time.time() + 60 > deadline:
            break
        try:
            run_job(D, job, state, deadline)
        except Exception:
            err = traceback.format_exc(); log("FAILED", job["id"], err[-1500:])
            (state / "errors" / f"{job['id']}.txt").write_text(err)
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def run_queue(jobs, state, deadline):
    jobs = [j for j in jobs if not (state / "jobs" / f"{j['id']}.json").exists()
            and not (state / "errors" / f"{j['id']}.txt").exists()]
    if not jobs or time.time() + 60 > deadline:
        return
    shutil.rmtree(state / "locks", ignore_errors=True); (state / "locks").mkdir()
    write_json(state / "queue.json", jobs)
    n = torch.cuda.device_count() if torch.cuda.is_available() else 1
    if n <= 1:
        worker(state, 0, deadline); return
    needs = {(b, j["fold"]) for j in jobs for b in (j["cfg"]["bases"] if j["cfg"].get("base") == "fusion"
                                                    else [j["cfg"].get("base", "clim")]) if b != "clim"}
    for kind, f in sorted(needs):
        try:
            ridge_base(Data(torch.device("cuda:0")), f, state / "cache", kind)
        except Exception:
            log("base cache failed", kind, f, traceback.format_exc()[-800:])  # the job itself will record the error  # build shared cache once, before workers race
    procs = [subprocess.Popen([sys.executable, __file__, "--worker", str(g), "--out", str(state.parent),
                               "--deadline", str(deadline), "--cfg", str(state / "cfg.json")]) for g in range(n)]
    for p in procs:
        p.wait()


def results(state):
    return [json.loads(f.read_text()) for f in sorted((state / "jobs").glob("*.json"))]


def table(state):
    """name -> {fold: mean score over seeds}"""
    t = {}
    for r in results(state):
        if "score" in r:
            t.setdefault(r["name"], {}).setdefault(r["fold"], []).append(r["score"])
    return {n: {f: float(np.mean(v)) for f, v in d.items()} for n, d in t.items()}


def mean_dev(d):
    return float(np.mean([d[f] for f in DEV_FOLDS])) if all(f in d for f in DEV_FOLDS) else None


def load_pred(state, name, fold, seeds):
    ps = [np.load(state / "oof" / f"{name}__{fold}__s{s}.npz")["q"].astype(np.float32) * Q_STEP + Q_OFF
          for s in seeds if (state / "oof" / f"{name}__{fold}__s{s}.npz").exists()]
    return np.mean(ps, 0) if ps else None


def simplex_weights(P, y, iters=500):
    """Non-negative weights summing to 1 that minimise squared error (exponentiated gradient)."""
    G = P @ P.T / y.size; b = P @ y / y.size; w = np.full(len(P), 1 / len(P))
    for _ in range(iters):
        g = 2 * (G @ w - b); w = w * np.exp(-0.5 * (g - g.min()) / (np.ptp(g) + 1e-12)); w /= w.sum()
    return w


# ---------------------------------------------------------------- orchestration
def orchestrate(out, hours):
    start = time.time(); end = start + hours * 3600
    state = out / "amre_state"
    if not state.exists():  # resume from a previous Kaggle run attached as input
        prev = sorted(Path("/kaggle/input").rglob("amre_state")) if Path("/kaggle/input").exists() else []
        if prev:
            shutil.copytree(prev[-1], state, copy_function=shutil.copyfile); log("resumed state from", prev[-1])
        elif CFG.get("require_resume"):
            raise SystemExit("Previous state not found in /kaggle/input; stopping to avoid wasting GPU")
    for d in ["jobs", "oof", "ckpt", "cache", "errors", "locks"]:
        (state / d).mkdir(parents=True, exist_ok=True)
    for f in (state / "errors").glob("*.txt"):
        f.unlink()  # retry previously failed jobs once per session
    write_json(state / "cfg.json", CFG)
    CFG["kernels"] = {**CFG["kernels"], **CFG.get("extra_kernels", {})}
    write_json(state / "cfg.json", CFG)
    knames = list(CFG["kernels"])
    cands = {n: {**BASE, **v} for n, v in CFG["candidates"].items()}
    extra = state / "search.json"
    if extra.exists():
        cands.update(json.loads(extra.read_text()))
    for r in results(state):  # candidates trained in earlier sessions stay available
        if r["name"] not in knames and r.get("epochs"):
            cands.setdefault(r["name"], r["cfg"])

    def job(name, fold, seed, cfg=None, optional=False):
        cfg = cfg or (CFG["kernels"][name] if name in knames else cands[name])
        done = [r for r in results(state) if r.get("epochs")]
        per_ep = float(np.median([r["seconds"] / r["epochs"] for r in done])) if done else 4.0
        return dict(id=f"{name}__{fold}__s{seed}", name=name, cfg=cfg, fold=fold, seed=seed, kernel_names=knames,
                    estimate=per_ep * cfg.get("epochs", 5), optional=optional)

    search_end = start + hours * 3600 * 0.62  # keep the rest for holdout + final retrain
    unfinished = []  # interrupted jobs from an earlier session continue first
    for f in sorted((state / "ckpt").glob("*/last.pt")):
        name, fold, seed = f.parent.name.rsplit("__", 2)
        if name in cands and fold in DEV_FOLDS:
            unfinished.append(job(name, fold, int(seed[1:])))
    log("stage 1: kernel ridge + screening")
    run_queue([job(n, f, 0) for n in knames for f in list(DEV_FOLDS) + CFG.get("check_folds", [])], state, search_end)
    if unfinished:
        log("continuing interrupted jobs:", [j["id"] for j in unfinished])
    ids = {j["id"] for j in unfinished}
    run_queue(unfinished + [j for j in (job(n, CFG["screen_fold"], 0) for n in cands) if j["id"] not in ids], state, search_end)

    def ranked():
        t = table(state)
        return sorted([n for n in cands if CFG["screen_fold"] in t.get(n, {})], key=lambda n: -t[n][CFG["screen_fold"]])

    if CFG.get("pilot"):  # short remote check: timing + checkpoints; the main run resumes from here
        # leave one job deliberately interrupted so the next session must recover it
        D = Data(torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
        probe = job("unet", "may_a", 0)
        status = run_job(D, probe, state, end, stop_after=4)
        ok = safe_load(state / "ckpt" / probe["id"] / "last.pt") is not None
        shutil.rmtree(state / "cache", ignore_errors=True)
        write_json(out / "report.json", {"pilot": True, "probe": {"id": probe["id"], "status": status, "checkpoint_ok": ok},"code_version": code_version(), "dev_table": table(state),
                                         "seconds": {r["id"]: round(r["seconds"], 1) for r in results(state)},
                                         "errors": [f.name for f in (state / "errors").glob("*.txt")],
                                         "hours_used": round((time.time() - start) / 3600, 3)})
        log("PILOT FINISHED"); return

    log("stage 2: confirm top candidates on all dev folds")
    run_queue([job(n, f, 0) for n in ranked()[:CFG["top_k"]] for f in DEV_FOLDS], state, search_end)

    log("stage 3: random search around the best")
    rng = random.Random(123); trials = []; stale = 0
    best_screen = lambda: table(state)[ranked()[0]][CFG["screen_fold"]] if ranked() else -1e9
    reference = best_screen()
    for k in range(CFG["search_trials"]):
        name = f"{CFG.get('search_prefix', 'rs')}{k:02d}"
        if name not in cands:
            top = ranked()
            if not top:
                break
            parent = cands[rng.choice(top[:3])]; child = dict(parent)
            for key in rng.sample(sorted(SPACE), 4):
                child[key] = rng.choice(SPACE[key])
            if child["kind"] == "mlp":
                child["kind"] = "unet"
            if CFG.get("search_override"):
                child.update(CFG["search_override"])
            if child["base"] == "fusion":
                child.setdefault("bases", ["arc", "amb", "mos"])
            cands[name] = child
        trials.append(name)
        if len(trials) == 4 or k == CFG["search_trials"] - 1:  # generations of 4 so later ones learn from earlier
            write_json(extra, {n: c for n, c in cands.items() if n not in CFG["candidates"]})
            run_queue([job(n, CFG["screen_fold"], 0, optional=True) for n in trials], state, search_end)
            promote = [n for n in ranked()[:CFG["top_k"]] if n in trials]
            run_queue([job(n, f, 0, optional=True) for n in promote for f in DEV_FOLDS], state, search_end)
            trials = []
            now = best_screen(); stale = 0 if now > reference + 0.001 else stale + 1; reference = max(reference, now)
            log("search generation done; best screen", round(now, 4), "stale", stale)
            if stale >= CFG["patience"] or time.time() > search_end - 120:
                break

    log("stage 4: ensemble weights from dev folds")
    t = table(state)
    full_dev = sorted([n for n in t if mean_dev(t[n]) is not None], key=lambda n: -mean_dev(t[n]))
    assert full_dev, "no candidate finished all dev folds"
    best_nn = next((n for n in full_dev if n not in knames), full_dev[0])
    members = list(dict.fromkeys(full_dev[:10] + [n for n in full_dev if n not in knames][:3]))
    D = Data(torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
    truth = {f: D.Y[D.masks(f)[1]][torch.tensor(np.asarray(D.stamp[D.masks(f)[1]].hour % 3 == 0), device=D.dev)].cpu().numpy()
             for f in list(DEV_FOLDS) + ["holdout"]}
    preds = {n: {f: load_pred(state, n, f, [0]) for f in DEV_FOLDS} for n in members}
    W = np.zeros((len(members), 4))
    for v in range(4):
        y = np.concatenate([(truth[f] - 0)[..., v].ravel() for f in DEV_FOLDS]).astype(np.float64) - float(Q_OFF[v])
        P = np.stack([np.concatenate([preds[n][f][..., v].ravel() for f in DEV_FOLDS]) for n in members]).astype(np.float64) - float(Q_OFF[v])
        W[:, v] = simplex_weights(P, y)
    W[W < 0.03] = 0; W /= W.sum(0)
    keep = [i for i in range(len(members)) if W[i].sum() > 0]
    members = [members[i] for i in keep]; W = W[keep]
    ensemble = lambda ps: sum(W[i][None, None, None] * ps[i] for i in range(len(ps)))
    score_of = lambda p, y: float(1 - (np.sqrt(((p - y) ** 2).mean((0, 1, 2), dtype=np.float64)) / SCALE).mean())
    report = {"code_version": code_version(), "dev_table": {n: {**t[n], "mean_dev": mean_dev(t[n])} for n in full_dev},
              "members": members, "weights_per_var": {n: dict(zip(VARS, W[i].round(3).tolist())) for i, n in enumerate(members)},
              "ensemble_dev_optimistic": {f: score_of(ensemble([preds[n][f] for n in members]), truth[f]) for f in DEV_FOLDS},
              "best_single": best_nn}
    write_json(out / "report.json", report)

    log("stage 5: holdout (finalists only)")
    needed = list(dict.fromkeys(members + [best_nn]))
    if not CFG.get("skip_holdout"):
        run_queue([job(n, "holdout", s) for n in needed for s in range(1 if n in knames else CFG["holdout_seeds"])],
              state, start + hours * 3600 * 0.72)
    hp = {n: None if CFG.get("skip_holdout") else load_pred(state, n, "holdout", range(CFG["holdout_seeds"])) for n in needed}
    if all(v is not None for v in hp.values()):
        report["holdout"] = {"ensemble": score_of(ensemble([hp[n] for n in members]), truth["holdout"]),
                             **{n: score_of(hp[n], truth["holdout"]) for n in needed}}
        write_json(out / "report.json", report)
        log("holdout", report["holdout"])

    log("stage 6: retrain on all data and write submissions")
    seeds = range(CFG["final_seeds"])
    run_queue([job(n, "full", s) for s in seeds for n in needed if not (n in knames and s)], state, end)
    if CFG.get("final_all_kernels"):  # so any kernel can join the final blend offline
        run_queue([job(n, "full", 0, optional=True) for n in knames], state, end)
    sample = pd.read_csv(find("sample_submission.csv"))
    parts = sample["id"].str.split("_", expand=True)
    te_times = D.tte[np.asarray(pd.to_datetime(D.tte, format="%Y%m%d%H").hour % 3 == 0)]
    ti = parts[0].map({k: i for i, k in enumerate(te_times)}).values.astype(int)
    r, col = parts[1].values.astype(int), parts[2].values.astype(int)
    full = {n: load_pred(state, n, "full", seeds) for n in needed}
    missing = [n for n, v in full.items() if v is None]
    report["final_missing"] = missing
    report["final_seed_counts"] = {n: len(list((state / "jobs").glob(f"{n}__full__s*.json"))) for n in needed}
    (out / "submissions").mkdir(exist_ok=True)
    outputs = {}
    if not missing:
        outputs["ensemble"] = ensemble([full[n] for n in members])
    if full.get(best_nn) is not None:
        outputs["single"] = full[best_nn]
    for tag, P in outputs.items():
        sub = pd.DataFrame({"id": sample["id"]})
        for v, name in enumerate(VARS):
            col_v = P[ti, r, col, v].astype(np.float64)
            sub[name] = (np.clip(col_v, 0, 100) if v == 0 else col_v).round(3)
        assert list(sub.columns) == list(sample.columns) and len(sub) == len(sample) and np.isfinite(sub[VARS].values).all()
        assert sub["T"].between(220, 340).all() and sub[["U", "V"]].abs().values.max() < 60
        sub.to_csv(out / "submissions" / f"submission_{tag}.csv", index=False)
    if CFG.get("check_nn"):  # April predictions for the network members: robustness check only
        run_queue([job(n, "apr", 0, optional=True) for n in needed if n not in knames], state, end)
    report["resumed_jobs"] = (state / "resumed.txt").read_text().split("\n")[:-1] if (state / "resumed.txt").exists() else []
    report["failed_jobs"] = [f.stem for f in (state / "errors").glob("*.txt")]
    report["submissions"] = sorted(outputs);report["hours_used"] = round((time.time() - start) / 3600, 3)
    report["complete"] = not missing and all(c == (1 if n in knames else CFG["final_seeds"]) for n, c in report["final_seed_counts"].items())
    write_json(out / "report.json", report)
    shutil.rmtree(state / "cache", ignore_errors=True)  # large and cheap to rebuild
    log("FINISHED", "complete" if report["complete"] else "partial (resume to finish)", report["hours_used"], "h")


# ---------------------------------------------------------------- tests
def resume_test(out):
    """Interrupted + resumed training must match uninterrupted training."""
    D = Data(torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
    cfg = {**BASE, "width": 8, "epochs": 4, "lags": [-3, 0], "base": "clim"}
    weights = []
    for tag, stops in [("straight", [None]), ("resumed", [2, None])]:
        state = out / f"resume_{tag}"; shutil.rmtree(state, ignore_errors=True)
        for d in ["jobs", "oof", "ckpt", "cache"]:
            (state / d).mkdir(parents=True)
        job = dict(id="t__jun_a__s0", name="t", cfg=cfg, fold="jun_a", seed=0)
        for s in stops:
            status = run_job(D, job, state, time.time() + 1e6, stop_after=s)
        assert status == "done"
        weights.append(safe_load(state / "ckpt" / job["id"] / "model.pt")["ema"])
    diff = max(float((weights[0][k].float() - weights[1][k].float()).abs().max()) for k in weights[0])
    log("RESUME TEST max weight difference:", diff)
    assert diff < 1e-5
    p = out / "resume_resumed" / "ckpt" / "t__jun_a__s0" / "model.pt"
    p.write_bytes(p.read_bytes()[:-10]); assert safe_load(p) is None, "corruption not detected"
    log("RESUME TEST passed (and corrupted file rejected)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--resume-test", action="store_true")
    ap.add_argument("--hours", type=float); ap.add_argument("--out"); ap.add_argument("--cfg")
    ap.add_argument("--worker", type=int); ap.add_argument("--deadline", type=float)
    args, _ = ap.parse_known_args()
    out = Path(args.out) if args.out else (Path("/kaggle/working") if Path("/kaggle/working").exists()
                                           else Path(__file__).resolve().parents[1] / "results" / "engine")
    out.mkdir(parents=True, exist_ok=True)
    CFG.update(OVERRIDE)
    if args.cfg:
        CFG.update(json.loads(Path(args.cfg).read_text()))
    BASES.update(CFG.get("bases_extra", {}))
    if args.worker is not None:
        worker(out / "amre_state", args.worker, args.deadline); return
    if args.smoke:
        tiny = dict(width=8, epochs=2, lags=[0])
        CFG.update(top_k=1, search_trials=1, final_seeds=1, search_override=tiny,
                   candidates={"unet": tiny, "coarse_ridge": {**tiny, "kind": "coarse", "base": "ridge"},
                               "mlp": {**tiny, "kind": "mlp", "rank": 16}},
                   kernels={"kr_lin": CFG["kernels"]["kr_lin"]})
        BASE.update(tiny)
    if args.resume_test:
        resume_test(out); return
    log("AMRE engine", code_version(), "gpus:", torch.cuda.device_count())
    orchestrate(out, args.hours or CFG["hours"])


if __name__ == "__main__":
    main()
