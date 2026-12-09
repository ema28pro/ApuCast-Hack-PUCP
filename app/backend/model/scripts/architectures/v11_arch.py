"""Inference-only implementation of DailyTrajectoryUNetV11 (24h Seq2Seq + Valley-PCA + Per-Var ES)."""
from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("apucast.v11")

VARS = ("RH", "T", "U", "V")


def _finite_diff_1d(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Exact ONNX-exportable equivalent of torch.gradient(x, dim=dim)[0] (edge_order=1)."""
    if dim == 1:
        first = x[:, 1:2, :] - x[:, 0:1, :]
        mid = 0.5 * (x[:, 2:, :] - x[:, :-2, :])
        last = x[:, -1:, :] - x[:, -2:-1, :]
        return torch.cat([first, mid, last], dim=1)
    if dim == 2:
        first = x[:, :, 1:2] - x[:, :, 0:1]
        mid = 0.5 * (x[:, :, 2:] - x[:, :, :-2])
        last = x[:, :, -1:] - x[:, :, -2:-1]
        return torch.cat([first, mid, last], dim=2)
    raise ValueError(f"Unsupported dim={dim}")


def _compute_synoptic_fluid_maps(
    X_flat: torch.Tensor, mu_x: torch.Tensor, sd_x: torch.Tensor
) -> torch.Tensor:
    rh, t, u, v = X_flat[..., 0], X_flat[..., 1], X_flat[..., 2], X_flat[..., 3]
    du_dx, dv_dy = _finite_diff_1d(u, dim=2), _finite_diff_1d(v, dim=1)
    dv_dx, du_dy = _finite_diff_1d(v, dim=2), _finite_diff_1d(u, dim=1)
    dt_dx, dt_dy = _finite_diff_1d(t, dim=2), _finite_diff_1d(t, dim=1)
    drh_dx, drh_dy = _finite_diff_1d(rh, dim=2), _finite_diff_1d(rh, dim=1)
    w_sd = sd_x[2] + sd_x[3] + 1e-6
    return torch.stack(
        [
            (du_dx + dv_dy) / w_sd,
            (dv_dx - du_dy) / w_sd,
            -(u * dt_dx + v * dt_dy) / (w_sd * sd_x[1] + 1e-6),
            -(u * drh_dx + v * drh_dy) / (w_sd * sd_x[0] + 1e-6),
            torch.sqrt(dt_dx**2 + dt_dy**2 + 1e-6) / (sd_x[1] + 1e-6),
            torch.sqrt(u**2 + v**2 + 1e-6) / (0.5 * w_sd),
        ],
        dim=1,
    )


class EDSRBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        dropout: float = 0.08,
        dilation: int = 1,
        scale: float = 0.1,
    ):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.net = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=dilation, dilation=dilation),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
        )
        self.gamma = nn.Parameter(torch.full((1, out_ch, 1, 1), scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        return h + self.gamma * self.net(h)


class SpatialFiLM(nn.Module):
    def __init__(self, ch: int, cond_dim: int = 18):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(cond_dim, ch * 2), nn.GELU(), nn.Linear(ch * 2, ch * 2)
        )

    def forward(self, x: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        gb = self.mlp(cond_vec).unsqueeze(-1).unsqueeze(-1)
        g, b = gb.chunk(2, dim=1)
        return x * (1.0 + g) + b


class BottleneckSelfAttention2D(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        H: int = 18,
        W: int = 9,
        dropout: float = 0.08,
    ):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, H * W, dim) * 0.02)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.s1 = nn.Parameter(torch.full((1, 1, dim), 0.15))
        self.s2 = nn.Parameter(torch.full((1, 1, dim), 0.15))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        BT, C, H, W = x.shape
        tok = x.flatten(2).transpose(1, 2) + self.pos
        q = self.norm1(tok)
        out, _ = self.attn(q, q, q, need_weights=False)
        tok = tok + self.s1 * out
        tok = tok + self.s2 * self.ffn(self.norm2(tok))
        return tok.transpose(1, 2).view(BT, C, H, W)


class TemporalDayAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.08):
        super().__init__()
        self.time_pos = nn.Parameter(torch.randn(1, 24, dim) * 0.02)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.s1 = nn.Parameter(torch.full((1, 1, dim), 0.15))
        self.s2 = nn.Parameter(torch.full((1, 1, dim), 0.15))

    def forward(self, x: torch.Tensor, B: int, T: int = 24) -> torch.Tensor:
        _, C, H, W = x.shape
        xt = (
            x.view(B, T, C, H, W).permute(0, 3, 4, 1, 2).reshape(B * H * W, T, C)
            + self.time_pos[:, :T, :]
        )
        q = self.norm1(xt)
        out, _ = self.attn(q, q, q, need_weights=False)
        xt = xt + self.s1 * out
        xt = xt + self.s2 * self.ffn(self.norm2(xt))
        return xt.view(B, H, W, T, C).permute(0, 3, 4, 1, 2).reshape(B * T, C, H, W)


class DailyTrajectoryUNetV11(nn.Module):
    def __init__(self, base_ch: int = 56, dropout: float = 0.10):
        super().__init__()
        self.register_buffer("grid", torch.zeros(1, 70, 35, 2))
        self.register_buffer("topo", torch.zeros(13, 70, 35))
        self.register_buffer("dz_dx_u", torch.zeros(70, 35))
        self.register_buffer("dz_dy_u", torch.zeros(70, 35))
        self.register_buffer("cos_th", torch.ones(70, 35))
        self.register_buffer("sin_th", torch.zeros(70, 35))
        self.register_buffer("pca_map", torch.zeros(3, 70, 35))
        self.register_buffer("mu_x", torch.zeros(4))
        self.register_buffer("sd_x", torch.ones(4))
        self.register_buffer("res_sd", torch.ones(4))

        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 3
        self.hour_emb = nn.Embedding(24, 8)

        self.coarse_spatial = nn.Sequential(
            EDSRBlock(40, c1, dropout=dropout, dilation=1),
            EDSRBlock(c1, c1, dropout=dropout, dilation=2),
        )
        self.coarse_gru = nn.GRU(
            c1,
            c1 // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.coarse_proj = EDSRBlock(c1 * 2, c1, dropout=dropout)

        self.static_emb = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.hour_bias = nn.Parameter(torch.zeros(24, 4, 70, 35))

        in_fine = c1 + 80
        self.enc1 = nn.Sequential(
            EDSRBlock(in_fine, c1, dropout=dropout),
            EDSRBlock(c1, c1, dropout=dropout),
        )
        self.film1 = SpatialFiLM(c1, cond_dim=18)
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.enc2 = nn.Sequential(
            EDSRBlock(c2, c2, dropout=dropout),
            EDSRBlock(c2, c2, dropout=dropout),
        )
        self.film2 = SpatialFiLM(c2, cond_dim=18)
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)

        self.bot_conv1 = EDSRBlock(c3, c3, dropout=dropout)
        self.bot_spatial_attn = BottleneckSelfAttention2D(
            c3, num_heads=4, H=18, W=9, dropout=dropout
        )
        self.bot_temporal_attn = TemporalDayAttention(
            c3, num_heads=4, dropout=dropout
        )
        self.bot_conv2 = EDSRBlock(c3, c3, dropout=dropout, dilation=2)

        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = nn.Sequential(
            EDSRBlock(c2 + c2, c2, dropout=dropout),
            EDSRBlock(c2, c2, dropout=dropout),
        )
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = nn.Sequential(
            EDSRBlock(c1 + c1, c1, dropout=dropout),
            EDSRBlock(c1, c1, dropout=dropout),
        )

        h_in = c1 + 20
        self.head_rh_00 = nn.Sequential(EDSRBlock(h_in, c1, dropout=0.0), nn.Conv2d(c1, 1, 1))
        self.head_rh_night = nn.Sequential(EDSRBlock(h_in, c1, dropout=0.0), nn.Conv2d(c1, 1, 1))
        self.head_rh_day = nn.Sequential(EDSRBlock(h_in, c1, dropout=0.0), nn.Conv2d(c1, 1, 1))

        self.head_t_00 = nn.Sequential(EDSRBlock(h_in, c1, dropout=0.0), nn.Conv2d(c1, 1, 1))
        self.head_t_night = nn.Sequential(EDSRBlock(h_in, c1, dropout=0.0), nn.Conv2d(c1, 1, 1))
        self.head_t_day = nn.Sequential(EDSRBlock(h_in, c1, dropout=0.0), nn.Conv2d(c1, 1, 1))

        self.head_al_00 = nn.Sequential(EDSRBlock(h_in, c1 // 2, dropout=0.0), nn.Conv2d(c1 // 2, 1, 1))
        self.head_cr_00 = nn.Sequential(EDSRBlock(h_in, c1 // 2, dropout=0.0), nn.Conv2d(c1 // 2, 1, 1))
        self.head_al_night = nn.Sequential(EDSRBlock(h_in, c1 // 2, dropout=0.0), nn.Conv2d(c1 // 2, 1, 1))
        self.head_cr_night = nn.Sequential(EDSRBlock(h_in, c1 // 2, dropout=0.0), nn.Conv2d(c1 // 2, 1, 1))
        self.head_al_day = nn.Sequential(EDSRBlock(h_in, c1 // 2, dropout=0.0), nn.Conv2d(c1 // 2, 1, 1))
        self.head_cr_day = nn.Sequential(EDSRBlock(h_in, c1 // 2, dropout=0.0), nn.Conv2d(c1 // 2, 1, 1))

    def _time_channels(self, B: int, T: int, H: int, W: int, device: torch.device):
        h = torch.arange(T, device=device, dtype=torch.float32)
        a1, a2 = 2.0 * math.pi * h / 24.0, 4.0 * math.pi * h / 24.0
        base6 = torch.stack(
            [torch.sin(a1), torch.cos(a1), torch.sin(a2), torch.cos(a2), (h == 0).float(), h / 23.0],
            dim=1,
        )
        emb8 = self.hour_emb(torch.arange(T, device=device))
        cond14 = torch.cat([base6, emb8], dim=1)
        cond14_bt = cond14.unsqueeze(0).expand(B, T, 14).reshape(B * T, 14)
        t6 = base6.unsqueeze(0).expand(B, T, 6).reshape(B * T, 6, 1, 1).expand(B * T, 6, H, W)
        t14 = cond14_bt.unsqueeze(-1).unsqueeze(-1).expand(B * T, 14, H, W)
        return t6, t14, cond14_bt

    @staticmethod
    def _shift_day(x: torch.Tensor, delta: int) -> torch.Tensor:
        if delta < 0:
            k = -delta
            pad = x[:, :1].expand(-1, k, *([-1] * (x.ndim - 2)))
            return torch.cat([pad, x[:, :-k]], dim=1)
        k = delta
        pad = x[:, -1:].expand(-1, k, *([-1] * (x.ndim - 2)))
        return torch.cat([x[:, k:], pad], dim=1)

    def forward(self, X_day: torch.Tensor) -> torch.Tensor:
        B, T, _, _, _ = X_day.shape
        BT = B * T
        device = X_day.device

        X_00 = X_day[:, 0:1].expand(B, T, 17, 13, 4)
        X_n = (X_day - self.mu_x) / self.sd_x
        X00_n = (X_00 - self.mu_x) / self.sd_x
        d00_n = X_n - X00_n
        d1b_n = X_n - self._shift_day(X_n, -1)
        d1f_n = self._shift_day(X_n, +1) - X_n
        d3b_n = X_n - self._shift_day(X_n, -3)
        d3f_n = self._shift_day(X_n, +3) - X_n

        syn_reg_bt = X_n.mean(dim=(2, 3)).reshape(BT, 4)
        syn_c = _compute_synoptic_fluid_maps(
            X_day.reshape(BT, 17, 13, 4), self.mu_x, self.sd_x
        )
        t6_c, _, _ = self._time_channels(B, T, 17, 13, device)

        c_in = torch.cat(
            [
                X_n.reshape(BT, 17, 13, 4).permute(0, 3, 1, 2),
                X00_n.reshape(BT, 17, 13, 4).permute(0, 3, 1, 2),
                d00_n.reshape(BT, 17, 13, 4).permute(0, 3, 1, 2),
                d1b_n.reshape(BT, 17, 13, 4).permute(0, 3, 1, 2),
                d1f_n.reshape(BT, 17, 13, 4).permute(0, 3, 1, 2),
                d3b_n.reshape(BT, 17, 13, 4).permute(0, 3, 1, 2),
                d3f_n.reshape(BT, 17, 13, 4).permute(0, 3, 1, 2),
                syn_c,
                t6_c,
            ],
            dim=1,
        )

        hc = self.coarse_spatial(c_in)
        C1 = hc.shape[1]
        hc_seq = (
            hc.view(B, T, C1, 17, 13)
            .permute(0, 3, 4, 1, 2)
            .reshape(B * 17 * 13, T, C1)
        )
        gru_out, _ = self.coarse_gru(hc_seq)
        gru_map = (
            gru_out.view(B, 17, 13, T, C1)
            .permute(0, 3, 4, 1, 2)
            .reshape(BT, C1, 17, 13)
        )
        hc = self.coarse_proj(torch.cat([hc, gru_map], dim=1))

        grid_bt = self.grid.expand(BT, -1, -1, -1)
        hc_fine = F.grid_sample(
            hc, grid_bt, mode="bilinear", padding_mode="border", align_corners=True
        )
        syn_fine = F.grid_sample(
            syn_c, grid_bt, mode="bilinear", padding_mode="border", align_corners=True
        )
        gfs_raw = F.grid_sample(
            X_day.reshape(BT, 17, 13, 4).permute(0, 3, 1, 2),
            grid_bt,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        gfs_day = gfs_raw.view(B, T, 4, 70, 35)
        g_mu, g_sd = self.mu_x.view(1, 1, 4, 1, 1), self.sd_x.view(1, 1, 4, 1, 1)
        g_n = (gfs_day - g_mu) / g_sd
        g00_n = g_n[:, 0:1].expand(B, T, 4, 70, 35)

        gd00 = (g_n - g00_n).reshape(BT, 4, 70, 35)
        gd1b = (g_n - self._shift_day(g_n, -1)).reshape(BT, 4, 70, 35)
        gd1f = (self._shift_day(g_n, +1) - g_n).reshape(BT, 4, 70, 35)
        gd3b = (g_n - self._shift_day(g_n, -3)).reshape(BT, 4, 70, 35)
        gd3f = (self._shift_day(g_n, +3) - g_n).reshape(BT, 4, 70, 35)

        rh_f, t_f, u_f, v_f = gfs_raw[:, 0], gfs_raw[:, 1], gfs_raw[:, 2], gfs_raw[:, 3]
        w_sc = 0.5 * (self.sd_x[2] + self.sd_x[3]) + 1e-6
        v_al = (u_f * self.cos_th + v_f * self.sin_th) / w_sc
        v_cr = (-u_f * self.sin_th + v_f * self.cos_th) / w_sc
        ws_f = torch.sqrt(u_f**2 + v_f**2 + 1e-4) / w_sc
        oro_f = (u_f * self.dz_dx_u + v_f * self.dz_dy_u) / w_sc
        val_f = (u_f * self.dz_dy_u - v_f * self.dz_dx_u) / w_sc
        dew_f = ((t_f - 273.15) - (100.0 - rh_f.clamp(1.0, 100.0)) / 5.0) / 10.0
        t_day = gfs_day[:, :, 1]
        trange = (
            (t_day.max(dim=1, keepdim=True).values - t_day.min(dim=1, keepdim=True).values)
            .expand(B, T, 70, 35)
            .reshape(BT, 70, 35)
            / 10.0
        )
        tanom = (t_day - t_day.mean(dim=1, keepdim=True)).reshape(BT, 70, 35) / 5.0
        extras = torch.stack(
            [v_al, v_cr, ws_f, oro_f, val_f, dew_f, trange, tanom], dim=1
        )

        _, t14_f, cond14 = self._time_channels(B, T, 70, 35, device)
        cond18 = torch.cat([cond14, syn_reg_bt], dim=1)
        topo_bt = self.topo.unsqueeze(0).expand(BT, -1, -1, -1)
        pca_bt = self.pca_map.unsqueeze(0).expand(BT, -1, -1, -1)
        st_bt = self.static_emb.expand(BT, -1, -1, -1)

        f_in = torch.cat(
            [
                hc_fine,
                g_n.reshape(BT, 4, 70, 35),
                g00_n.reshape(BT, 4, 70, 35),
                gd00,
                gd1b,
                gd1f,
                gd3b,
                gd3f,
                extras,
                syn_fine,
                topo_bt,
                pca_bt,
                t14_f,
                st_bt,
            ],
            dim=1,
        )

        e1 = self.film1(self.enc1(f_in), cond18)
        e2 = self.film2(self.enc2(self.down1(e1)), cond18)
        b = self.bot_conv1(self.down2(e2))
        b = self.bot_spatial_attn(b)
        b = self.bot_temporal_attn(b, B, T)
        b = self.bot_conv2(b)

        u2 = F.interpolate(self.up2(b), size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(self.up1(d2), size=(70, 35), mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        head_in = torch.cat([d1, topo_bt, pca_bt, g_n.reshape(BT, 4, 70, 35)], dim=1)
        h_idx = torch.arange(T, device=device).unsqueeze(0).expand(B, T).reshape(BT)
        m00 = (h_idx == 0).float().view(BT, 1, 1, 1)
        mday = ((h_idx >= 14) & (h_idx <= 23)).float().view(BT, 1, 1, 1)
        mnight = 1.0 - m00 - mday

        d_rh = m00 * self.head_rh_00(head_in) + mnight * self.head_rh_night(head_in) + mday * self.head_rh_day(head_in)
        d_t = m00 * self.head_t_00(head_in) + mnight * self.head_t_night(head_in) + mday * self.head_t_day(head_in)
        d_al = m00 * self.head_al_00(head_in) + mnight * self.head_al_night(head_in) + mday * self.head_al_day(head_in)
        d_cr = m00 * self.head_cr_00(head_in) + mnight * self.head_cr_night(head_in) + mday * self.head_cr_day(head_in)

        ct = self.cos_th.view(1, 1, 70, 35)
        st_ = self.sin_th.view(1, 1, 70, 35)
        d_u = d_al * ct - d_cr * st_
        d_v = d_al * st_ + d_cr * ct

        delta = torch.cat([d_rh, d_t, d_u, d_v], dim=1) * self.res_sd.view(1, 4, 1, 1)
        pred = gfs_raw + delta + self.hour_bias[h_idx]
        return pred.view(B, T, 4, 70, 35).permute(0, 1, 3, 4, 2)


def _pack_into_days(
    X: np.ndarray, times: np.ndarray
) -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
    """Pack hourly GFS frames (H, 17, 13, 4) into UTC day trajectories (D, 24, 17, 13, 4)."""
    dates = [str(t)[:8] for t in times]
    hours = [int(str(t)[-2:]) for t in times]
    unique_dates = sorted(set(dates))
    date_to_d = {d: i for i, d in enumerate(unique_dates)}

    D = len(unique_dates)
    X_day = np.zeros((D, 24, 17, 13, 4), dtype=np.float32)
    valid = np.zeros((D, 24), dtype=bool)
    lookup: dict[str, tuple[int, int]] = {}

    for i, (dt, h) in enumerate(zip(dates, hours)):
        d = date_to_d[dt]
        X_day[d, h] = X[i]
        valid[d, h] = True
        lookup[str(times[i])] = (d, h)

    for d in range(D):
        vh = np.flatnonzero(valid[d])
        if len(vh) == 24 or len(vh) == 0:
            continue
        for h in range(24):
            if not valid[d, h]:
                X_day[d, h] = X_day[d, vh[np.argmin(np.abs(vh - h))]]

    return X_day, lookup


class V11EnsemblePredictor:
    """Loads one or more `v11_seed*.pt` checkpoints and runs per-variable ES inference on CPU/GPU."""

    def __init__(self, ckpt_paths: list[Path], max_seeds: int = 3) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt_paths = sorted(ckpt_paths)[: max(1, max_seeds)]
        self.seed_entries: list[dict] = []
        self.lo_clip: np.ndarray | None = None
        self.hi_clip: np.ndarray | None = None
        self._load()

    def _load(self) -> None:
        for path in self.ckpt_paths:
            ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
            base_ch = int(ckpt.get("base_ch", 56))
            var_to_ep: dict[str, int] = ckpt["var_to_ep"]
            snaps_fp16: dict[int, dict[str, torch.Tensor]] = ckpt["snapshots_by_ep_fp16"]

            # Convert state_dicts to fp32 once on load for fast CPU inference
            snaps_fp32: dict[int, dict[str, torch.Tensor]] = {}
            for ep, sd in snaps_fp16.items():
                snaps_fp32[int(ep)] = {
                    k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()
                }

            model = DailyTrajectoryUNetV11(base_ch=base_ch, dropout=0.0).to(self.device)
            model.eval()
            self.seed_entries.append(
                {
                    "path": path,
                    "model": model,
                    "var_to_ep": {v: int(e) for v, e in var_to_ep.items()},
                    "snaps": snaps_fp32,
                }
            )
            if self.lo_clip is None and "lo_clip" in ckpt:
                self.lo_clip = np.asarray(ckpt["lo_clip"], dtype=np.float32)
                self.hi_clip = np.asarray(ckpt["hi_clip"], dtype=np.float32)

        logger.info(
            "Loaded V11EnsemblePredictor with %d seed(s) on %s: %s",
            len(self.seed_entries),
            self.device,
            [p.name for p in self.ckpt_paths],
        )

    @torch.no_grad()
    def predict(
        self, X_raw: np.ndarray, times_raw: np.ndarray, target_times: np.ndarray
    ) -> np.ndarray:
        """
        Parameters
        ----------
        X_raw : (H, 17, 13, 4) float32 GFS frames (row 0 = north)
        times_raw : (H,) str 'YYYYMMDDHH' UTC
        target_times : (N,) str 'YYYYMMDDHH' UTC to return

        Returns
        -------
        Y : (N, 70, 35, 4) float32 WRF predictions (row 0 = south, Kaggle convention)
        """
        X_day, lookup = _pack_into_days(X_raw, times_raw)
        x_tensor = torch.from_numpy(X_day).to(self.device)
        D = X_day.shape[0]

        acc = np.zeros((D, 24, 70, 35, 4), dtype=np.float32)
        for entry in self.seed_entries:
            model: DailyTrajectoryUNetV11 = entry["model"]
            var_to_ep: dict[str, int] = entry["var_to_ep"]
            snaps: dict[int, dict[str, torch.Tensor]] = entry["snaps"]

            # Group variables sharing the same optimal epoch to avoid redundant forwards
            ep_to_vars: dict[int, list[int]] = {}
            for k, v in enumerate(VARS):
                ep_to_vars.setdefault(var_to_ep[v], []).append(k)

            seed_out = np.zeros((D, 24, 70, 35, 4), dtype=np.float32)
            for ep, var_indices in ep_to_vars.items():
                model.load_state_dict(snaps[ep], strict=True)
                pred_ep = model(x_tensor).cpu().numpy()
                for k in var_indices:
                    seed_out[..., k] = pred_ep[..., k]
            acc += seed_out

        P_day = acc / float(len(self.seed_entries))
        if self.lo_clip is not None and self.hi_clip is not None:
            P_day = np.clip(P_day, self.lo_clip, self.hi_clip).astype(np.float32)
        P_day[..., 0] = np.clip(P_day[..., 0], 0.0, 100.0)

        out = np.zeros((len(target_times), 70, 35, 4), dtype=np.float32)
        for i, t in enumerate(target_times):
            d, h = lookup[str(t)]
            out[i] = P_day[d, h]
        return out
