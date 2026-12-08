"""Residual UNet GFS->WRF. One config = one model in modelos_totales.

python cnn.py --id C01 [--width 48] [--window -6,-3,-1,0,1,3,6] [--tau 0] [--epochs 40] [--cuts O3] [--final]
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import lab

DEV = "cuda" if torch.cuda.is_available() else "cpu"
AMP = False  # fp16 autocast is 5x slower on GTX 16xx (no tensor cores) and overflowed at inference
torch.backends.cudnn.benchmark = True


class Block(nn.Module):
    def __init__(self, c: int, drop: float = 0.0):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)
        self.drop = nn.Dropout2d(drop)

    def forward(self, x):
        return x + self.c2(self.drop(F.gelu(self.c1(F.gelu(x)))))


class UNet(nn.Module):
    def __init__(self, cin: int, w: int = 48, nb: int = 2, drop: float = 0.0, ctx_in: int = 0):
        super().__init__()
        self.ctx = None
        if ctx_in:
            self.ctx = nn.Sequential(nn.Conv2d(ctx_in, 64, 3, padding=1), nn.GELU(),
                                     nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GELU(),
                                     nn.Conv2d(128, 128, 3, padding=1), nn.GELU(),
                                     nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 8 * w))
            nn.init.zeros_(self.ctx[-1].weight)
            nn.init.zeros_(self.ctx[-1].bias)
        self.inp = nn.Conv2d(cin, w, 3, padding=1)
        self.e1 = nn.Sequential(*[Block(w, drop) for _ in range(nb)])
        self.d1 = nn.Conv2d(w, 2 * w, 3, stride=2, padding=1)
        self.e2 = nn.Sequential(*[Block(2 * w, drop) for _ in range(nb)])
        self.d2 = nn.Conv2d(2 * w, 4 * w, 3, stride=2, padding=1)
        self.mid = nn.Sequential(*[Block(4 * w, drop) for _ in range(nb + 1)])
        self.u2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, stride=2)
        self.m2 = nn.Conv2d(4 * w, 2 * w, 1)
        self.f2 = nn.Sequential(*[Block(2 * w, drop) for _ in range(nb)])
        self.u1 = nn.ConvTranspose2d(2 * w, w, 2, stride=2)
        self.m1 = nn.Conv2d(2 * w, w, 1)
        self.f1 = nn.Sequential(*[Block(w, drop) for _ in range(nb)])
        self.out = nn.Conv2d(w, 4, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, xc=None):
        x1 = self.e1(self.inp(x))
        x2 = self.e2(self.d1(x1))
        h = self.d2(x2)
        if self.ctx is not None:
            g, b = self.ctx(xc).chunk(2, 1)
            h = h * (1 + g[:, :, None, None]) + b[:, :, None, None]
        x3 = self.mid(h)
        y2 = self.f2(self.m2(torch.cat([self.u2(x3), x2], 1)))
        y1 = self.f1(self.m1(torch.cat([self.u1(y2), x1], 1)))
        return self.out(F.gelu(y1))


class Feats:
    """Builds input tensors on the GPU from the dense hourly timeline."""

    def __init__(self, D: lab.Data, window: list[int], fit_idx: np.ndarray):
        self.D = D
        self.window = window
        G = D.G[D.tr_idx[fit_idx]]
        self.gm = G.reshape(-1, 4).mean(0)
        self.gs = G.reshape(-1, 4).std(0) + 1e-6
        R = D.Y[fit_idx] - G
        self.rs = R.reshape(-1, 4).std(0) + 1e-6
        Gn = (D.G - self.gm) / self.gs
        self.Gn = torch.tensor(Gn.transpose(0, 3, 1, 2), device=DEV)            # (T,4,70,35)
        self.Graw = torch.tensor(D.G.transpose(0, 3, 1, 2), device=DEV)
        st = lab.static_features(D.static).transpose(2, 0, 1)
        self.st = torch.tensor(st, device=DEV)
        self.n = len(D.timeline)
        hrs = D.hour
        self.day0 = np.arange(self.n) - hrs  # timeline index of 00 UTC of the same day
        self.cin = 4 * len(window) + 4 + st.shape[0] + 3
        X = D.X[D.tr_idx[fit_idx]]
        xm, xs = X.reshape(-1, 4).mean(0), X.reshape(-1, 4).std(0) + 1e-6
        self.xm, self.xs = xm, xs
        self.Xn = torch.tensor(((D.X - xm) / xs).transpose(0, 3, 1, 2), device=DEV)  # (T,4,17,13)
        self.ctx_in = 4 * len(window) + 4

    def xc(self, tl_idx: np.ndarray) -> torch.Tensor:
        tl = torch.tensor(tl_idx, device=DEV)
        parts = [self.Xn[(tl + k).clamp(0, self.n - 1)] for k in self.window]
        parts.append(self.Xn[torch.tensor(np.maximum(self.day0[tl_idx], 0), device=DEV)])
        return torch.cat(parts, 1)

    def x(self, tl_idx: np.ndarray) -> torch.Tensor:
        tl = torch.tensor(tl_idx, device=DEV)
        parts = [self.Gn[(tl + k).clamp(0, self.n - 1)] for k in self.window]
        parts.append(self.Gn[torch.tensor(np.maximum(self.day0[tl_idx], 0), device=DEV)])
        B = len(tl_idx)
        parts.append(self.st.expand(B, -1, -1, -1))
        h = torch.tensor(self.D.hour[tl_idx], device=DEV, dtype=torch.float32)
        ang = 2 * math.pi * h / 24
        tf = torch.stack([torch.sin(ang), torch.cos(ang), h / 24], 1)[:, :, None, None].expand(-1, -1, 70, 35)
        parts.append(tf)
        x = torch.cat(parts, 1)
        return F.pad(x, (0, 5, 0, 2), mode="replicate")  # 70x35 -> 72x40

    def base(self, tl_idx: np.ndarray) -> torch.Tensor:
        return self.Graw[torch.tensor(tl_idx, device=DEV)]


def train_one(D: lab.Data, cfg: dict, fit_idx: np.ndarray, cal_idx: np.ndarray | None,
              epochs: int, seed: int) -> tuple[nn.Module, Feats, int, list]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    fe = Feats(D, cfg["window"], fit_idx)
    ci = fe.ctx_in if cfg.get("ctx") else 0
    model = UNet(fe.cin, cfg["width"], cfg["blocks"], cfg["drop"], ci).to(DEV)
    ema = UNet(fe.cin, cfg["width"], cfg["blocks"], cfg["drop"], ci).to(DEV)
    ema.load_state_dict(model.state_dict())
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    bs = cfg["batch"]
    steps_per_epoch = math.ceil(len(fit_idx) / bs)
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=total, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=AMP and DEV == "cuda")
    rs = torch.tensor(fe.rs, device=DEV)[None, :, None, None]
    vw = torch.tensor((fe.rs / lab.DEN) ** 2, device=DEV, dtype=torch.float32)
    vw = (vw / vw.mean())[None, :, None, None]
    Y = torch.tensor(D.Y.transpose(0, 3, 1, 2), device=DEV)  # (Ntr,4,70,35)
    # recency weights over fit samples
    if cfg["tau"] > 0:
        import datetime as dt
        tt = [dt.datetime.strptime(s, "%Y%m%d%H") for s in D.t_train[fit_idx]]
        age = np.array([(tt[-1] - x).total_seconds() / 86400 for x in tt])
        sw = np.exp(-age / cfg["tau"])
        sw = sw / sw.mean()
    else:
        sw = np.ones(len(fit_idx))
    prob = sw / sw.sum()
    hist, best, best_ep, best_state = [], -1e9, 0, None
    step = 0
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        order = np.random.permutation(len(fit_idx))
        for b in range(steps_per_epoch):
            sel = order[b * bs:(b + 1) * bs]
            if cfg["tau"] > 0:
                sel = np.random.choice(len(fit_idx), size=bs, p=prob)
            idx = fit_idx[sel]
            tl = D.tr_idx[idx]
            x = fe.x(tl)
            target = (Y[idx] - fe.base(tl)) / rs
            with torch.autocast(DEV, dtype=torch.float16, enabled=AMP and DEV == "cuda"):
                out = model(x, fe.xc(tl) if model.ctx is not None else None)[:, :, :70, :35]
            loss = (((out.float() - target) ** 2) * vw).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            d = min(cfg["ema"], (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm.detach(), alpha=1 - d)
        rec = {"epoch": ep + 1, "loss": float(loss.detach()), "sec": round(time.time() - t0, 1)}
        if cal_idx is not None and len(cal_idx):
            pred = predict(ema, fe, D.tr_idx[cal_idx])
            s, _ = lab.skill(pred, D.Y[cal_idx])
            rec["cal"] = round(s, 5)
            if s > best:
                best, best_ep = s, ep + 1
                best_state = {k: v.detach().clone() for k, v in ema.state_dict().items()}
        hist.append(rec)
    if best_state is not None:
        ema.load_state_dict(best_state)
    else:
        best_ep = epochs
    return ema, fe, best_ep, hist


@torch.no_grad()
def predict(model: nn.Module, fe: Feats, tl_idx: np.ndarray, bs: int = 64) -> np.ndarray:
    model.eval()
    rs = torch.tensor(fe.rs, device=DEV)[None, :, None, None]
    outs = []
    for i in range(0, len(tl_idx), bs):
        tl = tl_idx[i:i + bs]
        with torch.autocast(DEV, dtype=torch.float16, enabled=AMP and DEV == "cuda"):
            o = model(fe.x(tl), fe.xc(tl) if model.ctx is not None else None)[:, :, :70, :35].float()
        outs.append((fe.base(tl) + o * rs).cpu().numpy())
    p = np.concatenate(outs).transpose(0, 2, 3, 1)
    p[..., 0] = np.clip(p[..., 0], 0, 100)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--window", default="-6,-3,-1,0,1,3,6")
    ap.add_argument("--tau", type=float, default=0.0, help="recency e-folding in days (0=off)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--cuts", default="O3")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--final", action="store_true", help="also fit on all train and predict test")
    ap.add_argument("--notes", default="")
    ap.add_argument("--ctx", action="store_true", help="global raw-GFS context encoder (FiLM)")
    a = ap.parse_args()
    cfg = {"ctx": a.ctx, "width": a.width, "blocks": a.blocks, "drop": a.drop, "window": [int(x) for x in a.window.split(",")],
           "tau": a.tau, "epochs": a.epochs, "lr": a.lr, "wd": a.wd, "batch": a.batch, "ema": a.ema,
           "seeds": [int(s) for s in a.seeds.split(",")], "notes": a.notes}
    D = lab.Data()
    metrics, oof = {}, {}
    best_eps = []
    for cut in ([] if a.cuts == "none" else a.cuts.split(",")):
        tr, cal, ev = D.split(cut)
        preds = []
        for seed in cfg["seeds"]:
            m, fe, bep, hist = train_one(D, cfg, tr, cal, a.epochs, seed)
            best_eps.append(bep)
            preds.append(predict(m, fe, D.tr_idx[ev]))
            print(f"[{a.id}] {cut} seed{seed} best_ep={bep} cal={max(h.get('cal', -9) for h in hist):.5f} "
                  f"sec/ep={np.mean([h['sec'] for h in hist]):.1f}", flush=True)
        p = np.mean(preds, 0)
        s, r = lab.skill(p, D.Y[ev])
        metrics[cut] = {"skill": round(s, 5), "rmse": [round(x, 5) for x in r], "best_epochs": best_eps[-len(cfg['seeds']):]}
        oof[cut] = p
        print(f"[{a.id}] {cut} eval skill={s:.5f} rmse={np.round(r, 4).tolist()}", flush=True)
    test = None
    if a.final:
        ep = int(round(np.mean(best_eps))) if best_eps else a.epochs
        ep = max(8, int(round(ep * 1.1))) if best_eps else a.epochs
        allidx = np.arange(len(D.t_train))
        preds = []
        for seed in cfg["seeds"]:
            m, fe, _, _ = train_one(D, cfg, allidx, None, ep, seed)
            preds.append(predict(m, fe, D.tg_idx))
            run = lab.RUNS / a.id
            run.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": {k: v.cpu() for k, v in m.state_dict().items()}, "cfg": cfg, "seed": seed,
                        "epochs": ep, "cin": fe.cin, "ctx_in": fe.ctx_in if cfg.get("ctx") else 0,
                        "norm": {"gm": fe.gm, "gs": fe.gs, "rs": fe.rs, "xm": fe.xm, "xs": fe.xs},
                        "fit": "all train (2024-01..2024-07-01), EMA weights"}, run / f"weights_seed{seed}.pt")
        test = np.mean(preds, 0)
        metrics["final_epochs"] = ep
        print(f"[{a.id}] final fit {ep} epochs, test pred {test.shape}", flush=True)
    lab.save_run(a.id, "cnn_unet", cfg, metrics, oof, test)


if __name__ == "__main__":
    main()
