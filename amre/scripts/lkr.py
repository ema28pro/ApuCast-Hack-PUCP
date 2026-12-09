"""AMRE-LKR: learned kernel ridge. Instead of hand-set weights, the relevance of every GFS point, variable and time
part, the kernel mix, the ridge, the recency, the hour similarity and the GFS-anomaly share (per variable) are learned
by gradient through the closed-form solution, on episodes that mimic the competition: fit on earlier days, predict a
later block after a random gap. One model per map sector. Usage: python lkr.py FOLD [FOLD ...]"""
import json, math, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from common import *
import amre_train as A

CFG = dict(sectors=(3, 2), sigma=0.4, iters=120, lr=0.04, query_days=10, max_gap=15, support=1400, pixels=160, base_days=21)


class Sector:
    def __init__(self, D, trn, rows, cy, cx, ids, c):
        self.D, self.c, dev = D, c, D.dev
        ft = torch.tensor(trn, device=dev); self.ft, self.pt = ft, torch.tensor(rows, device=dev)
        X = D.X
        T, U, V = X[..., 1], X[..., 2], X[..., 3]
        ddy = lambda f: torch.gradient(f, dim=1)[0]; ddx = lambda f: torch.gradient(f, dim=2)[0]
        X = torch.cat([X, torch.stack([(U ** 2 + V ** 2).sqrt(), ddx(V) + ddy(U), ddx(U) - ddy(V),
                                       (ddx(T) ** 2 + ddy(T) ** 2).sqrt()], -1)], -1)
        li = D.lag_index([-2, -1, 0])
        gc = torch.stack([X[ft[D.hour[ft] == k]].mean(0) for k in range(24)]); sd = X[ft].std((0, 1, 2))
        a = (X - gc[D.hour]) / sd
        seq = a[li]                                                            # (N, 3, 17, 13, 8)
        feat = torch.stack([seq[:, 2], seq.mean(1), 0.5 * (seq[:, 2] - seq[:, 0])], 1)
        mu = feat[ft].mean(0); s = feat[ft].std(0, unbiased=False).clamp_min(0.15)
        self.feat = (feat - mu) / s                                            # (N, 3, 17, 13, 8)
        st = D.static_np
        gy, gx = np.meshgrid(st["gfs_lats"], st["gfs_lons"], indexing="ij")
        w = np.exp(-0.5 * ((gy - cy) ** 2 + (gx - cx) ** 2) / c["sigma"] ** 2); w = np.sqrt(w / w.mean())
        self.prior = torch.tensor(w, dtype=torch.float32, device=dev)
        # target: anomaly from the (recent) hourly climatology; a learned share of the local GFS anomaly is removed
        clim = A.climatology(D, trn, c["base_days"])
        raw = D.X.permute(0, 3, 1, 2)
        I = F.grid_sample(raw, D.grid.expand(len(raw), -1, -1, -1), align_corners=True).permute(0, 2, 3, 1)
        Ic = torch.stack([I[ft[D.hour[ft] == k]].mean(0) for k in range(24)])
        ti = torch.tensor(ids, device=dev)
        pick = lambda z: z.reshape(len(z), 2450, 4)[:, ti]
        self.clim = pick(clim)[D.hour]                                          # (N, P, 4)
        self.ia = pick(I - Ic[D.hour])
        self.n = D.n
        R = pick(D.Y) - self.clim[:self.n]
        self.scale = R[ft].std(0).clamp_min(1e-6)                               # per pixel and variable
        self.R = R
        self.days = torch.tensor(D.stamp.values.astype("datetime64[h]").astype(np.int64) / 24.0, device=dev)
        zero = lambda *s: torch.zeros(s, device=dev, requires_grad=True)
        self.p = dict(space=zero(17, 13), chan=zero(8), part=zero(3), mix=zero(3), ell=zero(1), lam=zero(1), age=zero(1),
                      floor=zero(1), beta=zero(4), pixel=zero(1))

    def features(self, i):
        p = self.p
        smooth = F.avg_pool2d(F.pad(p["space"][None, None], (1, 1, 1, 1), mode="replicate"), 3, 1)[0, 0]
        w = (self.prior * smooth.exp())[None, :, :, None] * p["chan"].exp()[None, None, None] * p["part"].exp()[:, None, None, None]
        return (self.feat[i] * w[None]).flatten(1) / math.sqrt(self.feat[0].numel())

    def solve(self, sup, qry, pix):
        p = self.p; D = self.D
        a, b = self.features(sup), self.features(qry)
        mix = torch.softmax(p["mix"] + torch.tensor([math.log(2.0), 0.0, 0.0], device=D.dev), 0)
        ell = 2.0 * p["ell"].exp()

        def kern(u):
            dot = (u @ a.T).double()                                            # float32 product: twice as fast
            d2 = (u.pow(2).sum(1).double()[:, None] + a.pow(2).sum(1).double()[None] - 2 * dot).clamp_min(0)
            return mix[0] * dot + mix[1] * dot.pow(2) + mix[2] * torch.exp(-d2 / ell)

        floor = torch.sigmoid(p["floor"] - 0.4)
        hk = lambda i, j: floor + (1 - floor) * (1 + torch.cos((D.hour[i][:, None] - D.hour[j][None]).double() * math.pi / 12)) / 2
        K = kern(a) * hk(sup, sup); Q = kern(b) * hk(qry, sup)
        age = self.days[sup].max() - self.days[sup] + 1
        reg = 1.2 * p["lam"].exp() * torch.exp(age / (90 * p["age"].exp()))
        reg = torch.where(D.hour[sup] == 0, reg * 1e6, reg)                     # the restart hour is a different regime
        K = (K + K.T) / 2 + torch.diag(reg)
        beta = 0.6 + p["beta"]
        T = (self.R[sup][:, pix] - beta * self.ia[sup][:, pix]) / self.scale[pix]
        sol = torch.cholesky_solve(T.reshape(len(sup), -1).double(), torch.linalg.cholesky(K))
        P = (Q @ sol).float().reshape(len(qry), -1, 4) * self.scale[pix]
        return P + beta * self.ia[qry][:, pix]                                  # anomaly from the climatology

    def learn(self, trn, seed):
        c = self.c; D = self.D; rng = np.random.RandomState(seed); torch.manual_seed(seed)
        day = np.array([x[:8] for x in D.t[trn]]); days = np.unique(day)
        opt = torch.optim.Adam(list(self.p.values()), lr=c["lr"])
        scale = torch.tensor(SCALE, device=D.dev)
        hr = D.hour.cpu().numpy()
        for it in range(c["iters"]):
            start = rng.randint(len(days) // 3, len(days) - c["query_days"] // 2)
            q_days = days[start:start + c["query_days"]]
            gap = rng.randint(0, c["max_gap"] + 1)
            s_days = days[:max(start - gap, 20)]
            qry = trn[np.isin(day, q_days) & (hr[trn] % 3 == 0) & (hr[trn] != 0)]
            sup = trn[np.isin(day, s_days) & ~np.isin(day, q_days)]
            if len(sup) > c["support"]:
                sup = np.sort(rng.choice(sup, c["support"], replace=False))
            pix = torch.tensor(rng.choice(self.R.shape[1], min(c["pixels"], self.R.shape[1]), replace=False), device=D.dev)
            sup_t, q_t = torch.tensor(sup, device=D.dev), torch.tensor(qry, device=D.dev)
            err = self.solve(sup_t, q_t, pix) - self.R[q_t][:, pix]
            loss = (err.pow(2).mean((0, 1)).sqrt() / scale).mean()
            prior = 0.002 * (self.p["space"].pow(2).mean() + self.p["chan"].pow(2).mean() + self.p["beta"].pow(2).mean())
            opt.zero_grad(); (loss + prior).backward(); opt.step()

    def predict(self):
        with torch.no_grad():
            pix = torch.arange(self.R.shape[1], device=self.D.dev)
            return self.solve(self.ft, self.pt, pix) + self.clim[self.pt]


def lkr_fit_predict(D, trn, rows, c, learn=True, log=False):
    st = D.static_np
    wlat, wlon = st["wrf_lats"].astype(np.float32), st["wrf_lons"].astype(np.float32)
    fy, fx = (a.ravel() for a in np.meshgrid(wlat, wlon, indexing="ij"))
    ny, nx = c["sectors"]
    P = torch.zeros((len(rows), 2450, 4), device=D.dev); total = np.zeros(2450); info = []
    for cy in np.linspace(wlat[0], wlat[-1], ny):
        for cx in np.linspace(wlon[0], wlon[-1], nx):
            blend = (np.maximum(1 - np.abs(fy - cy) / ((wlat[-1] - wlat[0]) / (ny - 1)), 0)
                     * np.maximum(1 - np.abs(fx - cx) / ((wlon[-1] - wlon[0]) / (nx - 1)), 0))
            ids = np.flatnonzero(blend > 1e-6)
            m = Sector(D, trn, rows, cy, cx, ids, c)
            if learn:
                m.learn(trn, len(info))
            b = torch.tensor(blend[ids], dtype=torch.float32, device=D.dev)
            P[:, torch.tensor(ids, device=D.dev)] += m.predict() * b[None, :, None]; total[ids] += blend[ids]
            info.append({k: np.round(v.detach().cpu().numpy(), 2).tolist() for k, v in m.p.items() if k != "space"})
    P /= torch.tensor(total, dtype=torch.float32, device=D.dev)[None, :, None]
    P = P.reshape(len(rows), 70, 35, 4); P[..., 0].clamp_(0, 100)
    if log:
        print("learned (first sector):", info[0], flush=True)
    return P


if __name__ == "__main__":
    if "--quick" in sys.argv:
        sys.argv.remove("--quick"); CFG.update(iters=50, support=900, pixels=96, lr=0.06)
    torch.set_num_threads(8)
    D = A.Data(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    for fold in sys.argv[1:] or ["may_b"]:
        trn, val = D.masks(fold); val = val[(D.stamp[val].hour % 3 == 0) & (D.stamp[val].hour != 0)]
        T = D.Y[val].cpu().numpy()
        for learn in (False, True):
            t0 = time.time()
            P = lkr_fit_predict(D, trn, val, CFG, learn=learn, log=learn).cpu().numpy()
            s, r = score(P, T)
            print(fold, "learned" if learn else "initial", "score(without 00)", round(s, 5), r, f"{time.time() - t0:.0f}s", flush=True)
