"""Different families with different inductive bias: predict EOF coefficients of the WRF anomaly from EOFs of the GFS
history with randomised trees, nearest analogues and an ensemble of small MLPs. Judged by single score and by what
they add to the current ensemble (dev folds only)."""
import json, time
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor
from common import *
import amre_train as A
import combine_lib as C
import stack

torch.set_num_threads(8)
D = C.D
X = D.X.numpy(); Y = D.Y.numpy(); hour = D.hour.numpy(); n = D.n; I = None
lags = D.lag_index([-6, -3, 0, 3]).numpy()
day0 = np.array([D.pos.get(x.normalize(), i) for i, x in enumerate(D.stamp)])
harm = D.harm.numpy()
folds = list(A.DEV_FOLDS)


def design(trn, rows, k=120):
    sd = X[trn].reshape(-1, 4).std(0)
    gc = np.stack([X[trn[hour[trn] == h]].mean(0) for h in range(24)])
    An = ((X - gc[hour]) / sd).astype(np.float32)
    F = np.concatenate([An[lags[:, j]].reshape(len(X), -1) for j in range(lags.shape[1])] + [An[day0].reshape(len(X), -1)], 1)
    mu = F[trn].mean(0)
    _, _, Vt = torch.pca_lowrank(torch.from_numpy(F[trn] - mu), q=k, center=False, niter=4)[0:3] if False else (None, None, None)
    U, S, V = torch.pca_lowrank(torch.from_numpy(F[trn] - mu), q=k, center=False, niter=4)
    Z = ((F - mu) @ V.numpy()); Z /= Z[trn].std(0)[0]
    return np.concatenate([Z[trn], harm[trn] * 1.0, hour[trn, None] / 6.0], 1), np.concatenate([Z[rows], harm[rows], hour[rows, None] / 6.0], 1)


def targets(trn, rank=150):
    clim = np.stack([Y[trn[hour[trn] == h]].mean(0) for h in range(24)])
    R = (Y[trn] - clim[hour[trn]]) / SCALE.astype(np.float32)
    R = torch.from_numpy(R.reshape(len(trn), -1)); m = R.mean(0)
    U, S, V = torch.pca_lowrank(R - m, q=rank, center=False, niter=4)
    return ((R - m) @ V).numpy(), V.numpy(), m.numpy(), clim


def decode(P, V, m, clim, rows):
    out = (P @ V.T + m).reshape(-1, 70, 35, 4) * SCALE.astype(np.float32) + clim[hour[rows]]
    out[..., 0] = out[..., 0].clip(0, 100)
    return out.astype(np.float32)


def trees(Ftr, Ttr, Fva):
    m = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2, max_features=0.5, n_jobs=8, random_state=0)
    return m.fit(Ftr, Ttr).predict(Fva)


def analog(Ftr, Ttr, Fva, k=25):
    w = np.ones(Ftr.shape[1], np.float32); w[40:] = 0.25; w[-5:] = 3.0
    d = torch.cdist(torch.from_numpy((Fva * w).astype(np.float32)), torch.from_numpy((Ftr * w).astype(np.float32)))
    v, i = d.topk(k, largest=False)
    weight = torch.softmax(-v ** 2 / (v[:, :1] ** 2 + 1e-6) * 3, 1).numpy()
    return np.einsum("nk,nkr->nr", weight, Ttr[i.numpy()])


def mlps(Ftr, Ttr, Fva, members=8):
    Ft, Fv, T = torch.from_numpy(Ftr.astype(np.float32)), torch.from_numpy(Fva.astype(np.float32)), torch.from_numpy(Ttr)
    mu, sd = Ft.mean(0), Ft.std(0) + 1e-6; Ft, Fv = (Ft - mu) / sd, (Fv - mu) / sd
    out = 0
    for s in range(members):
        torch.manual_seed(s)
        net = torch.nn.Sequential(torch.nn.Linear(Ft.shape[1], 384), torch.nn.GELU(), torch.nn.Dropout(0.3),
                                  torch.nn.Linear(384, 384), torch.nn.GELU(), torch.nn.Dropout(0.3), torch.nn.Linear(384, T.shape[1]))
        skip = torch.nn.Linear(Ft.shape[1], T.shape[1]); torch.nn.init.zeros_(skip.weight)
        opt = torch.optim.AdamW([*net.parameters(), *skip.parameters()], lr=1e-3, weight_decay=0.1)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, total_steps=60 * int(np.ceil(len(Ft) / 64)))
        for ep in range(60):
            for b in torch.randperm(len(Ft)).split(64):
                loss = (net(Ft[b]) + skip(Ft[b]) - T[b]).pow(2).sum(1).mean() / 100
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        net.eval()
        with torch.no_grad():
            out = out + (net(Fv) + skip(Fv)).numpy()
    return out / members


if __name__ == "__main__":
    names = [x for x in C.available(folds) if (x, "full") in C.OOF]
    strength = {x: np.mean([score(C.get(x, f), C.truth(f))[0] for f in folds]) for x in names}
    top = sorted(names, key=strength.get, reverse=True)[:30]
    res = {}
    for fold in folds:
        trn, rows = C.rows(fold)
        Ftr, Fva = design(trn, rows); T, V, m, clim = targets(trn)
        for name, fn in [("eof_trees", trees), ("eof_analog", analog), ("eof_mlp", mlps)]:
            t0 = time.time(); P = decode(np.asarray(fn(Ftr, T, Fva), np.float32), V, m, clim, rows)
            np.save(C.CACHE / f"{name}__{fold}.npy", P)
            res.setdefault(name, {})[fold] = score(P, C.truth(fold))[0]
            print(fold, name, round(res[name][fold], 4), f"{time.time() - t0:.0f}s", flush=True)
    ref = stack.lofo(top)["mean"]
    for name in list(res):
        res[name]["gain"] = stack.lofo(top + [name])["mean"] - ref
        E = np.concatenate([(C.get(name, f) - C.truth(f))[..., 3].ravel()[::5] for f in folds])
        B = np.concatenate([(C.get(top[0], f) - C.truth(f))[..., 3].ravel()[::5] for f in folds])
        res[name]["corr_V"] = float(np.corrcoef(E, B)[0, 1])
        print(name, "gain", round(res[name]["gain"], 5), "V error corr", round(res[name]["corr_V"], 3), flush=True)
    res["all_gain"] = stack.lofo(top + ["eof_trees", "eof_analog", "eof_mlp"])["mean"] - ref
    print("all three gain", round(res["all_gain"], 5))
    (ROOT / "results" / "eof_family.json").write_text(json.dumps(res, indent=1))
