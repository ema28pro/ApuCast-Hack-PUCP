"""Faithful re-implementation of the official CNN baseline (dnl-v0-baseline.ipynb), scored per fold.
Usage: python baseline.py jun_a holdout [--epochs 25]
Notebook behaviour kept on purpose: best epoch is picked on the validation block (optimistic)."""
import argparse, json, time
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from common import *

ap = argparse.ArgumentParser(); ap.add_argument("folds", nargs="+"); ap.add_argument("--epochs", type=int, default=25)
args = ap.parse_args()
torch.set_num_threads(8)
tr, st = load("train"), static()
X, Y, t = tr["X"], tr["Y"], tr["times"]
dev = "cuda" if torch.cuda.is_available() else "cpu"


def windows(X, t):
    ts = pd.to_datetime(t, format="%Y%m%d%H"); pos = {k: i for i, k in enumerate(ts)}
    return np.stack([X[[pos.get(k - pd.Timedelta(hours=l), i) for i, k in enumerate(ts)]] for l in (2, 1, 0)], 1)


W = windows(X, t); H = hours(t)
LAT, LON = np.meshgrid(st["wrf_lats"], st["wrf_lons"], indexing="ij")
glat, glon = st["gfs_lats"], st["gfs_lons"]
GRID = torch.tensor(np.stack([(LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1,
                              (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1], -1)[None], dtype=torch.float32, device=dev)
dem = st["dem"]; DEM = torch.tensor((dem - dem.mean()) / dem.std(), dtype=torch.float32, device=dev)[None, None]


class Net(nn.Module):
    def __init__(self, w=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(14, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.dec = nn.Sequential(nn.Conv2d(w + 9, w, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, 4, 1))

    def forward(self, x, h):
        B = x.shape[0]; x = x.permute(0, 1, 4, 2, 3).reshape(B, 12, 17, 13)
        a = 2 * np.pi * h / 24
        hh = torch.stack([torch.sin(a), torch.cos(a)], 1)[..., None, None].expand(B, 2, 17, 13)
        f = F.grid_sample(self.enc(torch.cat([x, hh], 1)), GRID.expand(B, -1, -1, -1), align_corners=True)
        f = torch.cat([f, DEM.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1)
        return self.dec(f).permute(0, 2, 3, 1)


tt = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
out_file = ROOT / "results" / "baseline.json"
results = json.loads(out_file.read_text()) if out_file.exists() else {}
for fold in FOLDS + [HOLDOUT]:
    if fold[0] not in args.folds:
        continue
    trn, val = split(t, fold)
    torch.manual_seed(0); np.random.seed(0)
    mu, sd = X[trn].mean((0, 1, 2)), X[trn].std((0, 1, 2))
    clim = np.stack([Y[trn & (H == k)].mean(0) for k in range(24)])
    asd = (Y[trn] - clim[H[trn]]).std((0, 1, 2))
    C, S = tt(clim), tt(asd)
    Wn = tt((W - mu) / sd); hh = torch.tensor(H, device=dev); Yt = tt(Y)
    model = Net().to(dev); itr = np.where(trn)[0]; iva = np.where(val)[0]
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=args.epochs * int(np.ceil(len(itr) / 32)))
    best, hist, t0 = (-9e9, None), [], time.time()
    for ep in range(args.epochs):
        model.train(); np.random.shuffle(itr)
        for s in range(0, len(itr), 32):
            b = itr[s:s + 32]; h = hh[b]
            loss = F.mse_loss(model(Wn[b], h.float()), (Yt[b] - C[h]) / S)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        model.eval()
        with torch.no_grad():
            P = np.concatenate([(C[hh[iva[s:s + 128]]] + model(Wn[iva[s:s + 128]], hh[iva[s:s + 128]].float()) * S).cpu().numpy()
                                for s in range(0, len(iva), 128)])
        P[..., 0] = P[..., 0].clip(0, 100)
        sc = score(P, Y[val], t[val]); hist.append(round(sc[0], 4))
        if sc[0] > best[0]:
            best = sc
        print(fold[0], ep + 1, round(sc[0], 4), sc[1], f"{time.time() - t0:.0f}s", flush=True)
    results[fold[0]] = {"best": best[0], "rmse": best[1], "last": hist[-1], "history": hist,
                        "epochs": args.epochs, "seconds": round(time.time() - t0), "device": dev}
    out_file.write_text(json.dumps(results, indent=1))
