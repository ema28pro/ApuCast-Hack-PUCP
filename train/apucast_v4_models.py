"""ApuCast v4.3: Familias especializadas + Dinámica de fluidos + TTA multi-paso + Especialista Viento.

Familias:
  1. resunet   : ResUNetSE + BottleneckSelfAttention2D + predicción multi-paso [t-1, t, t+1]
                 (3x supervisión temporal + Temporal TTA en inferencia).
  2. fno       : FNO2DResNet (Fourier 32-bit + ConvNeXt sin Norm + dinámica de fluidos).
  3. convgru   : TemporalConvGRUNet (Bidirectional ConvGRU 12 lags + Dilated EDSR).
  4. wind_spec : WindSpecialistNet (ResUNet+Attn dedicado 100 % a U y V sin conflicto de gradientes).
  5. ridge     : SynopticPixelRidge (transferencia lineal cerrada por píxel + PCA sinóptico).
  + Especialista 00 UTC: fine-tuning dedicado de resunet + ridge exclusivos para h == 0 (WRF restart).
"""

from __future__ import annotations

import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from apucast_v4_features import (
    CENTER_IDX,
    LAGS,
    compute_dynamic_physics_maps,
)

LAG_M24_IDX = LAGS.index(-24)
LAG_M3_IDX = LAGS.index(-3)
LAG_P3_IDX = LAGS.index(3)
LAG_M1_IDX = LAGS.index(-1)
LAG_P1_IDX = LAGS.index(1)

DYN_CH = 27   # 21 físicos 24h + 6 dinámica de fluidos sinóptica
HOUR_CH = 13  # 4 armónicos + 1 is_00utc + 8 embedding horario
CTX_CH = DYN_CH + 12 + HOUR_CH  # 52 canales en 70x35
SYN_CH = 6    # canales de dinámica de fluidos en 17x13


# ---------------------------------------------------------------------------
# Pérdidas alineadas con Kaggle (4 vars y especialista Viento U,V) + EMA
# ---------------------------------------------------------------------------

class SkillScoreLoss(nn.Module):
    def __init__(self, clim_rmse: torch.Tensor, wind_speed_weight: float = 0.06, eps: float = 1e-6):
        super().__init__()
        self.register_buffer("clim_rmse", clim_rmse.float().view(4))
        self.wind_speed_weight = wind_speed_weight
        self.eps = eps

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        diff = pred.float() - target.float()
        sq = diff * diff
        if sample_weights is not None:
            w = sample_weights.float().view(-1, 1, 1, 1)
            w = w / (w.mean() + 1e-8)
            mse_var = (sq * w).mean(dim=(0, 1, 2))
        else:
            mse_var = sq.mean(dim=(0, 1, 2))
        loss = (torch.sqrt(mse_var + self.eps) / self.clim_rmse).mean()

        if self.wind_speed_weight > 0.0:
            ws_p = torch.sqrt(pred[..., 2].float() ** 2 + pred[..., 3].float() ** 2 + 1e-4)
            ws_t = torch.sqrt(target[..., 2].float() ** 2 + target[..., 3].float() ** 2 + 1e-4)
            ws_sq = (ws_p - ws_t) ** 2
            ws_mse = (ws_sq * sample_weights.float().view(-1, 1, 1)).mean() if sample_weights is not None else ws_sq.mean()
            ws_denom = 0.5 * (self.clim_rmse[2] + self.clim_rmse[3])
            loss = loss + self.wind_speed_weight * (torch.sqrt(ws_mse + self.eps) / ws_denom)
        return loss


class WindSkillLoss(nn.Module):
    """Pérdida dedicada 100 % a las componentes de viento (U, V) + magnitud |V|."""

    def __init__(self, clim_rmse: torch.Tensor, wind_speed_weight: float = 0.10, eps: float = 1e-6):
        super().__init__()
        self.register_buffer("clim_uv", clim_rmse.float().view(4)[2:4])
        self.wind_speed_weight = wind_speed_weight
        self.eps = eps

    def forward(
        self,
        pred_uv: torch.Tensor,
        target_uv: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        diff = pred_uv.float() - target_uv.float()
        sq = diff * diff
        if sample_weights is not None:
            w = sample_weights.float().view(-1, 1, 1, 1)
            w = w / (w.mean() + 1e-8)
            mse_uv = (sq * w).mean(dim=(0, 1, 2))
        else:
            mse_uv = sq.mean(dim=(0, 1, 2))
        loss = (torch.sqrt(mse_uv + self.eps) / self.clim_uv).mean()

        if self.wind_speed_weight > 0.0:
            ws_p = torch.sqrt(pred_uv[..., 0].float() ** 2 + pred_uv[..., 1].float() ** 2 + 1e-4)
            ws_t = torch.sqrt(target_uv[..., 0].float() ** 2 + target_uv[..., 1].float() ** 2 + 1e-4)
            ws_sq = (ws_p - ws_t) ** 2
            ws_mse = (ws_sq * sample_weights.float().view(-1, 1, 1)).mean() if sample_weights is not None else ws_sq.mean()
            loss = loss + self.wind_speed_weight * (torch.sqrt(ws_mse + self.eps) / self.clim_uv.mean())
        return loss


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.985):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


# ---------------------------------------------------------------------------
# Bloques EDSR + FiLM geográfico + Bottleneck Self-Attention + FNO32
# ---------------------------------------------------------------------------

def _hour_harmonics(h: torch.Tensor, H: int, W: int) -> torch.Tensor:
    ang1 = 2.0 * math.pi * h / 24.0
    ang2 = 4.0 * math.pi * h / 24.0
    is_00 = (h == 0).to(ang1.dtype)
    hh = torch.stack([torch.sin(ang1), torch.cos(ang1), torch.sin(ang2), torch.cos(ang2), is_00], dim=1)
    return hh[:, :, None, None].expand(-1, 5, H, W)


class SEBlock(nn.Module):
    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, 1),
            nn.GELU(),
            nn.Conv2d(mid, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class EDSRBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.08, dilation: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=dilation, dilation=dilation)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.se = SEBlock(out_ch)
        self.scale = nn.Parameter(torch.full((1, out_ch, 1, 1), 0.2))
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv1(x))
        h = self.drop(h)
        h = self.se(self.conv2(h))
        return self.skip(x) + self.scale * h


class SpatialFiLM(nn.Module):
    def __init__(self, ch: int, H: int = 70, W: int = 35):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, ch, H, W))
        self.beta = nn.Parameter(torch.zeros(1, ch, H, W))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + 0.1 * self.gamma) + self.beta


class BottleneckSelfAttention2D(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, H: int = 18, W: int = 9, dropout: float = 0.05):
        super().__init__()
        self.pos_emb = nn.Parameter(torch.zeros(1, H * W, dim))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.scale1 = nn.Parameter(torch.full((1, 1, dim), 0.15))
        self.scale2 = nn.Parameter(torch.full((1, 1, dim), 0.15))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        q = tokens + self.pos_emb[:, : H * W, :]
        attn_out, _ = self.attn(q, q, q, need_weights=False)
        tokens = tokens + self.scale1 * attn_out
        tokens = tokens + self.scale2 * self.ffn(tokens)
        return tokens.transpose(1, 2).reshape(B, C, H, W)


class ConvNeXtNoNormBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.08):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.pw1 = nn.Conv2d(dim, dim * 2, kernel_size=1)
        self.pw2 = nn.Conv2d(dim * 2, dim, kernel_size=1)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x)
        h = F.gelu(self.pw1(h))
        h = self.drop(self.pw2(h))
        return x + self.gamma * h


class SpectralConv2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, modes_h: int = 16, modes_w: int = 10):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.modes_h = modes_h
        self.modes_w = modes_w
        scale = 1.0 / (in_ch * out_ch) ** 0.5
        self.w1_r = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes_h, modes_w))
        self.w1_i = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes_h, modes_w))
        self.w2_r = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes_h, modes_w))
        self.w2_i = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes_h, modes_w))

    @staticmethod
    def _cmul(xr: torch.Tensor, xi: torch.Tensor, wr: torch.Tensor, wi: torch.Tensor) -> torch.Tensor:
        real = torch.einsum("bihw,iohw->bohw", xr, wr) - torch.einsum("bihw,iohw->bohw", xi, wi)
        imag = torch.einsum("bihw,iohw->bohw", xr, wi) + torch.einsum("bihw,iohw->bohw", xi, wr)
        return torch.complex(real, imag)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        B, _, H, W = x.shape
        with torch.amp.autocast("cuda", enabled=False):
            x_ft = torch.fft.rfft2(x.float(), norm="ortho")
            mh = min(self.modes_h, H // 2)
            mw = min(self.modes_w, W // 2 + 1)
            out_ft = torch.zeros(B, self.out_ch, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
            top = x_ft[:, :, :mh, :mw]
            bot = x_ft[:, :, -mh:, :mw]
            out_ft[:, :, :mh, :mw] = self._cmul(
                top.real, top.imag, self.w1_r[:, :, :mh, :mw].float(), self.w1_i[:, :, :mh, :mw].float()
            )
            out_ft[:, :, -mh:, :mw] = self._cmul(
                bot.real, bot.imag, self.w2_r[:, :, :mh, :mw].float(), self.w2_i[:, :, :mh, :mw].float()
            )
            out = torch.fft.irfft2(out_ft, s=(H, W), norm="ortho")
        return out.to(orig_dtype)


class ConvGRUCell(nn.Module):
    def __init__(self, in_ch: int, hid_ch: int):
        super().__init__()
        self.hid_ch = hid_ch
        self.gates = nn.Conv2d(in_ch + hid_ch, 2 * hid_ch, 3, padding=1)
        self.cand = nn.Conv2d(in_ch + hid_ch, hid_ch, 3, padding=1)

    def forward(self, x: torch.Tensor, h: torch.Tensor | None) -> torch.Tensor:
        if h is None:
            h = torch.zeros(x.shape[0], self.hid_ch, x.shape[2], x.shape[3], device=x.device, dtype=x.dtype)
        z, r = torch.sigmoid(self.gates(torch.cat([x, h], dim=1))).chunk(2, dim=1)
        n = torch.tanh(self.cand(torch.cat([x, r * h], dim=1)))
        return (1.0 - z) * h + z * n


# ---------------------------------------------------------------------------
# Clase base común (con encoder sinóptico profundo + contexto fluido 52ch)
# ---------------------------------------------------------------------------

class BaseApuCastV4(nn.Module):
    def __init__(
        self,
        grid: torch.Tensor,
        topo: torch.Tensor,
        dz_dx_u: torch.Tensor,
        dz_dy_u: torch.Tensor,
        mu_x: torch.Tensor,
        sd_x: torch.Tensor,
        clim: torch.Tensor,
        anom_sd: torch.Tensor,
        n_lags: int = len(LAGS),
    ):
        super().__init__()
        self.n_lags = n_lags
        self.register_buffer("grid", grid.float())
        self.register_buffer("topo", topo.float())
        self.register_buffer("dz_dx_u", dz_dx_u.float())
        self.register_buffer("dz_dy_u", dz_dy_u.float())
        self.register_buffer("mu_x", mu_x.float())
        self.register_buffer("sd_x", sd_x.float())
        self.register_buffer("clim", clim.float())
        self.register_buffer("anom_sd", anom_sd.float())
        self.alpha_logit = nn.Parameter(torch.zeros(1, 1, 1, 4))
        self.hour_emb = nn.Embedding(24, 8)
        nn.init.normal_(self.hour_emb.weight, std=0.02)

    def _hour_map(self, h_idx: torch.Tensor, H: int, W: int) -> torch.Tensor:
        hh = _hour_harmonics(h_idx.float(), H, W)
        emb = self.hour_emb(h_idx)[:, :, None, None].expand(-1, 8, H, W)
        return torch.cat([hh, emb], dim=1)

    def _build_fine_context(self, x_raw: torch.Tensor, h_idx: torch.Tensor):
        B = x_raw.shape[0]
        gfs_t, syn_coarse, dyn = compute_dynamic_physics_maps(
            x_raw, self.grid, self.dz_dx_u, self.dz_dy_u, self.mu_x, self.sd_x
        )  # dyn: (B, 27, 70, 35)
        topo = self.topo.unsqueeze(0).expand(B, -1, -1, -1)
        hm = self._hour_map(h_idx, 70, 35)
        return gfs_t, syn_coarse, torch.cat([dyn, topo, hm], dim=1)  # (B, 52, 70, 35)

    def _hybrid_base(self, gfs_t: torch.Tensor, h_idx: torch.Tensor) -> torch.Tensor:
        alpha = torch.sigmoid(self.alpha_logit)
        return alpha * gfs_t + (1.0 - alpha) * self.clim[h_idx]


# ---------------------------------------------------------------------------
# Familia 1: ResUNetMultiStep (Self-Attention + Multi-paso [t-1, t, t+1] + TTA)
# ---------------------------------------------------------------------------

class ResUNetMultiStep(BaseApuCastV4):
    """Predice [Y(t-1), Y(t), Y(t+1)] simultáneamente (3x supervisión + Temporal TTA)."""

    def __init__(self, *args, base_ch: int = 44, dropout: float = 0.08, **kwargs):
        super().__init__(*args, **kwargs)
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 3
        coarse_in = self.n_lags * 4 + SYN_CH + 5  # 48 + 6 fluidos + 5 diurnos

        # Encoder sinóptico profundo con dilatación 2 -> ve TODA la caja 17x13 (450 km)
        self.coarse_enc = nn.Sequential(
            EDSRBlock(coarse_in, c1, dropout=dropout, dilation=1),
            EDSRBlock(c1, c1, dropout=dropout, dilation=2),
            EDSRBlock(c1, c1, dropout=dropout, dilation=1),
        )
        self.static_emb = nn.Parameter(torch.zeros(1, 8, 70, 35))

        in_fine = c1 + CTX_CH + 8
        self.enc1 = EDSRBlock(in_fine, c1, dropout=dropout)
        self.film1 = SpatialFiLM(c1)
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.enc2 = EDSRBlock(c2, c2, dropout=dropout)
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.bottleneck = nn.Sequential(
            EDSRBlock(c3, c3, dropout=dropout),
            BottleneckSelfAttention2D(c3, num_heads=4, H=18, W=9, dropout=dropout),
            EDSRBlock(c3, c3, dropout=dropout, dilation=2),
        )
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = EDSRBlock(c2 + c2, c2, dropout=dropout)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = EDSRBlock(c1 + c1, c1, dropout=dropout)

        # Cabezas multi-paso: 3 pasos (t-1, t, t+1) x 2 variables cada cabeza
        self.head_thermo = nn.Sequential(EDSRBlock(c1 + 16, c1, dropout=0.0), nn.Conv2d(c1, 6, 1))
        self.head_wind = nn.Sequential(EDSRBlock(c1 + 16, c1, dropout=0.0), nn.Conv2d(c1, 6, 1))

    def forward_multistep(self, x_raw: torch.Tensor, h_idx: torch.Tensor) -> torch.Tensor:
        """Devuelve (B, 3, 70, 35, 4) correspondiente a [t-1, t, t+1]."""
        B = x_raw.shape[0]
        gfs_t, syn_coarse, fine_ctx = self._build_fine_context(x_raw, h_idx)

        x_norm = (x_raw - self.mu_x) / self.sd_x
        x_flat = x_norm.permute(0, 1, 4, 2, 3).reshape(B, self.n_lags * 4, 17, 13)
        f_coarse = self.coarse_enc(torch.cat([x_flat, syn_coarse, _hour_harmonics(h_idx.float(), 17, 13)], dim=1))
        f_up = F.grid_sample(
            f_coarse, self.grid.expand(B, -1, -1, -1), mode="bilinear", align_corners=True, padding_mode="border"
        )

        x_in = torch.cat([f_up, fine_ctx, self.static_emb.expand(B, -1, -1, -1)], dim=1)
        x_pad = F.pad(x_in, (0, 1, 0, 2), mode="replicate")
        e1 = self.enc1(x_pad)
        e1 = torch.cat([self.film1(e1[:, :, :70, :35]), e1[:, :, :70, 35:]], dim=3)
        e1 = F.pad(e1, (0, 0, 0, 2), mode="replicate")

        e2 = self.enc2(self.down1(e1))
        b = self.bottleneck(self.down2(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        feat = d1[:, :, :70, :35]

        topo = self.topo.unsqueeze(0).expand(B, -1, -1, -1)
        gfs_n = ((gfs_t - self.mu_x) / self.sd_x).permute(0, 3, 1, 2)
        skip_phys = torch.cat([feat, topo, gfs_n], dim=1)

        out_th = self.head_thermo(skip_phys).view(B, 3, 2, 70, 35)
        out_wi = self.head_wind(skip_phys).view(B, 3, 2, 70, 35)
        delta = torch.cat([out_th, out_wi], dim=2).permute(0, 1, 3, 4, 2) * self.anom_sd  # (B, 3, 70, 35, 4)

        h_m1 = (h_idx - 1) % 24
        h_p1 = (h_idx + 1) % 24
        base_m1 = self._hybrid_base(gfs_t, h_m1)
        base_0 = self._hybrid_base(gfs_t, h_idx)
        base_p1 = self._hybrid_base(gfs_t, h_p1)
        bases = torch.stack([base_m1, base_0, base_p1], dim=1)
        return bases + delta

    def forward(self, x_raw: torch.Tensor, h_idx: torch.Tensor) -> torch.Tensor:
        return self.forward_multistep(x_raw, h_idx)[:, 1]


# ---------------------------------------------------------------------------
# Familia 2: FNO2DResNet (Fourier 32-bit + Dinámica de fluidos)
# ---------------------------------------------------------------------------

class FNOBlock2D(nn.Module):
    def __init__(self, width: int, modes_h: int = 16, modes_w: int = 10, dropout: float = 0.08):
        super().__init__()
        self.spec = SpectralConv2d(width, width, modes_h, modes_w)
        self.pw = nn.Conv2d(width, width, 1)
        self.scale = nn.Parameter(torch.full((1, width, 1, 1), 0.2))
        self.local = ConvNeXtNoNormBlock(width, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.spec(x) + self.pw(x))
        return self.local(x + self.scale * h)


class FNO2DResNet(BaseApuCastV4):
    def __init__(self, *args, width: int = 48, n_blocks: int = 4, dropout: float = 0.08, **kwargs):
        super().__init__(*args, **kwargs)
        coarse_in = self.n_lags * 4 + SYN_CH + 5
        self.coarse_enc = nn.Sequential(
            EDSRBlock(coarse_in, width, dropout=dropout, dilation=1),
            EDSRBlock(width, width, dropout=dropout, dilation=2),
        )
        self.static_emb = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.stem = nn.Sequential(nn.Conv2d(width + CTX_CH + 8, width, 1), nn.GELU())
        self.film = SpatialFiLM(width)
        self.blocks = nn.ModuleList([FNOBlock2D(width, modes_h=16, modes_w=10, dropout=dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(
            nn.Conv2d(width + 16, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, 4, 1),
        )

    def forward(self, x_raw: torch.Tensor, h_idx: torch.Tensor) -> torch.Tensor:
        B = x_raw.shape[0]
        gfs_t, syn_coarse, fine_ctx = self._build_fine_context(x_raw, h_idx)

        x_norm = (x_raw - self.mu_x) / self.sd_x
        x_flat = x_norm.permute(0, 1, 4, 2, 3).reshape(B, self.n_lags * 4, 17, 13)
        f_coarse = self.coarse_enc(torch.cat([x_flat, syn_coarse, _hour_harmonics(h_idx.float(), 17, 13)], dim=1))
        f_up = F.grid_sample(
            f_coarse, self.grid.expand(B, -1, -1, -1), mode="bilinear", align_corners=True, padding_mode="border"
        )

        h = self.film(self.stem(torch.cat([f_up, fine_ctx, self.static_emb.expand(B, -1, -1, -1)], dim=1)))
        for blk in self.blocks:
            h = blk(h)

        topo = self.topo.unsqueeze(0).expand(B, -1, -1, -1)
        gfs_n = ((gfs_t - self.mu_x) / self.sd_x).permute(0, 3, 1, 2)
        delta = self.head(torch.cat([h, topo, gfs_n], dim=1)).permute(0, 2, 3, 1) * self.anom_sd
        return self._hybrid_base(gfs_t, h_idx) + delta


# ---------------------------------------------------------------------------
# Familia 3: TemporalConvGRUNet
# ---------------------------------------------------------------------------

class TemporalConvGRUNet(BaseApuCastV4):
    def __init__(self, *args, hid_ch: int = 36, dec_ch: int = 56, dropout: float = 0.08, **kwargs):
        super().__init__(*args, **kwargs)
        self.fwd_cell = ConvGRUCell(4 + 5, hid_ch)
        self.bwd_cell = ConvGRUCell(4 + 5, hid_ch)
        self.syn_proj = nn.Conv2d(SYN_CH, hid_ch, 3, padding=1)
        self.static_emb = nn.Parameter(torch.zeros(1, 8, 70, 35))

        in_dec = hid_ch * 3 + CTX_CH + 8
        self.stem = nn.Conv2d(in_dec, dec_ch, 1)
        self.film = SpatialFiLM(dec_ch)
        self.dil1 = EDSRBlock(dec_ch, dec_ch, dropout=dropout, dilation=1)
        self.dil2 = EDSRBlock(dec_ch, dec_ch, dropout=dropout, dilation=2)
        self.dil4 = EDSRBlock(dec_ch, dec_ch, dropout=dropout, dilation=4)
        self.dil8 = EDSRBlock(dec_ch, dec_ch, dropout=dropout, dilation=8)
        self.fuse = EDSRBlock(dec_ch * 2 + 16, dec_ch, dropout=0.0, dilation=1)
        self.head = nn.Conv2d(dec_ch, 4, 1)

    def forward(self, x_raw: torch.Tensor, h_idx: torch.Tensor) -> torch.Tensor:
        B = x_raw.shape[0]
        gfs_t, syn_coarse, fine_ctx = self._build_fine_context(x_raw, h_idx)
        x_norm = (x_raw - self.mu_x) / self.sd_x
        hh_c = _hour_harmonics(h_idx.float(), 17, 13)

        hf = None
        for t in range(self.n_lags):
            xt = torch.cat([x_norm[:, t].permute(0, 3, 1, 2), hh_c], dim=1)
            hf = self.fwd_cell(xt, hf)
            if t == CENTER_IDX:
                hf_center = hf

        hb = None
        for t in range(self.n_lags - 1, -1, -1):
            xt = torch.cat([x_norm[:, t].permute(0, 3, 1, 2), hh_c], dim=1)
            hb = self.bwd_cell(xt, hb)
            if t == CENTER_IDX:
                hb_center = hb

        f_syn = F.gelu(self.syn_proj(syn_coarse))
        f_coarse = torch.cat([hf_center, hb_center, f_syn], dim=1)
        f_up = F.grid_sample(
            f_coarse, self.grid.expand(B, -1, -1, -1), mode="bilinear", align_corners=True, padding_mode="border"
        )

        h0 = self.film(F.gelu(self.stem(torch.cat([f_up, fine_ctx, self.static_emb.expand(B, -1, -1, -1)], dim=1))))
        h1 = self.dil1(h0)
        h2 = self.dil2(h1)
        h4 = self.dil4(h2)
        h8 = self.dil8(h4)
        topo = self.topo.unsqueeze(0).expand(B, -1, -1, -1)
        gfs_n = ((gfs_t - self.mu_x) / self.sd_x).permute(0, 3, 1, 2)
        delta = self.head(self.fuse(torch.cat([h1, h8, topo, gfs_n], dim=1))).permute(0, 2, 3, 1) * self.anom_sd
        return self._hybrid_base(gfs_t, h_idx) + delta


# ---------------------------------------------------------------------------
# Familia 4: WindSpecialistNet (ResUNet+Attn dedicado 100 % a U y V)
# ---------------------------------------------------------------------------

class WindSpecialistNet(BaseApuCastV4):
    """Arquitectura dedicada exclusivamente a optimizar U y V (sin conflicto con RH/T)."""

    def __init__(self, *args, base_ch: int = 44, dropout: float = 0.08, **kwargs):
        super().__init__(*args, **kwargs)
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 3
        coarse_in = self.n_lags * 4 + SYN_CH + 5

        self.coarse_enc = nn.Sequential(
            EDSRBlock(coarse_in, c1, dropout=dropout, dilation=1),
            EDSRBlock(c1, c1, dropout=dropout, dilation=2),
            EDSRBlock(c1, c1, dropout=dropout, dilation=1),
        )
        self.static_emb = nn.Parameter(torch.zeros(1, 12, 70, 35))

        in_fine = c1 + CTX_CH + 12
        self.enc1 = EDSRBlock(in_fine, c1, dropout=dropout)
        self.film1 = SpatialFiLM(c1)
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.enc2 = EDSRBlock(c2, c2, dropout=dropout)
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.bottleneck = nn.Sequential(
            EDSRBlock(c3, c3, dropout=dropout),
            BottleneckSelfAttention2D(c3, num_heads=4, H=18, W=9, dropout=dropout),
            EDSRBlock(c3, c3, dropout=dropout, dilation=2),
        )
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = EDSRBlock(c2 + c2, c2, dropout=dropout)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = EDSRBlock(c1 + c1, c1, dropout=dropout)

        self.head_uv = nn.Sequential(
            EDSRBlock(c1 + 16, c1, dropout=0.0),
            EDSRBlock(c1, c1 // 2, dropout=0.0),
            nn.Conv2d(c1 // 2, 2, 1),
        )

    def forward(self, x_raw: torch.Tensor, h_idx: torch.Tensor) -> torch.Tensor:
        """Devuelve (B, 70, 35, 2) en unidades físicas [U, V]."""
        B = x_raw.shape[0]
        gfs_t, syn_coarse, fine_ctx = self._build_fine_context(x_raw, h_idx)

        x_norm = (x_raw - self.mu_x) / self.sd_x
        x_flat = x_norm.permute(0, 1, 4, 2, 3).reshape(B, self.n_lags * 4, 17, 13)
        f_coarse = self.coarse_enc(torch.cat([x_flat, syn_coarse, _hour_harmonics(h_idx.float(), 17, 13)], dim=1))
        f_up = F.grid_sample(
            f_coarse, self.grid.expand(B, -1, -1, -1), mode="bilinear", align_corners=True, padding_mode="border"
        )

        x_in = torch.cat([f_up, fine_ctx, self.static_emb.expand(B, -1, -1, -1)], dim=1)
        x_pad = F.pad(x_in, (0, 1, 0, 2), mode="replicate")
        e1 = self.enc1(x_pad)
        e1 = torch.cat([self.film1(e1[:, :, :70, :35]), e1[:, :, :70, 35:]], dim=3)
        e1 = F.pad(e1, (0, 0, 0, 2), mode="replicate")

        e2 = self.enc2(self.down1(e1))
        b = self.bottleneck(self.down2(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        feat = d1[:, :, :70, :35]

        topo = self.topo.unsqueeze(0).expand(B, -1, -1, -1)
        gfs_n = ((gfs_t - self.mu_x) / self.sd_x).permute(0, 3, 1, 2)
        delta_uv = self.head_uv(torch.cat([feat, topo, gfs_n], dim=1)).permute(0, 2, 3, 1) * self.anom_sd[2:4]
        base_uv = self._hybrid_base(gfs_t, h_idx)[..., 2:4]
        return base_uv + delta_uv


# ---------------------------------------------------------------------------
# Familia 5: SynopticPixelRidge (Kernel regional multi-escala + PCA sinóptico)
# ---------------------------------------------------------------------------

class SynopticPixelRidge:
    """Transferencia lineal regularizada por píxel con contexto local + regional suavizado + PCA."""

    def __init__(self, n_pca: int = 32, alpha_frac: float = 0.08):
        self.n_pca = n_pca
        self.alpha_frac = alpha_frac
        self.pca_mean: np.ndarray | None = None
        self.pca_comp: np.ndarray | None = None
        self.feat_mean: np.ndarray | None = None
        self.feat_std: np.ndarray | None = None
        self.coef: np.ndarray | None = None
        self.clim: np.ndarray | None = None

    @staticmethod
    def _interp_lags(W: np.ndarray, grid_np: np.ndarray, lag_indices: tuple[int, ...]) -> np.ndarray:
        grid_t = torch.from_numpy(grid_np)
        chunks = []
        for s in range(0, len(W), 128):
            w_sub = W[s : s + 128]
            parts = []
            for li in lag_indices:
                x = torch.from_numpy(w_sub[:, li]).permute(0, 3, 1, 2)  # (B, 4, 17, 13)
                fine = F.grid_sample(x, grid_t.expand(len(x), -1, -1, -1), align_corners=True, padding_mode="border")
                parts.append(fine.flatten(2).permute(0, 2, 1).numpy())
                if li == CENTER_IDX:
                    # Kernel regional 3x3 suavizado + anomalía local respecto al entorno regional
                    xp = F.pad(x, (1, 1, 1, 1), mode="replicate")
                    reg = F.avg_pool2d(xp, kernel_size=3, stride=1)
                    reg_f = F.grid_sample(reg, grid_t.expand(len(x), -1, -1, -1), align_corners=True, padding_mode="border")
                    parts.append(reg_f.flatten(2).permute(0, 2, 1).numpy())
                    parts.append((fine - reg_f).flatten(2).permute(0, 2, 1).numpy())
            chunks.append(np.concatenate(parts, axis=-1))
        return np.concatenate(chunks, axis=0).astype(np.float32)

    def _build_shared(self, W: np.ndarray, hours: np.ndarray, fit_pca: bool = False) -> np.ndarray:
        # Combina campo en t y tendencia (t - t-3) para PCA sinóptico más informativo
        flat = np.concatenate(
            [W[:, CENTER_IDX].reshape(len(W), -1), (W[:, CENTER_IDX] - W[:, LAG_M3_IDX]).reshape(len(W), -1)],
            axis=1,
        ).astype(np.float64)
        if fit_pca:
            self.pca_mean = flat.mean(axis=0, keepdims=True)
            centered = flat - self.pca_mean
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            k = min(self.n_pca, vt.shape[0])
            self.pca_comp = vt[:k].T.astype(np.float32)
        pcs = ((flat - self.pca_mean) @ self.pca_comp).astype(np.float32)
        ang1 = 2.0 * np.pi * hours / 24.0
        ang2 = 4.0 * np.pi * hours / 24.0
        is_00 = (hours == 0).astype(np.float32)
        hh = np.column_stack([np.sin(ang1), np.cos(ang1), np.sin(ang2), np.cos(ang2), is_00]).astype(np.float32)
        return np.concatenate([pcs, hh], axis=1)

    def fit(self, W: np.ndarray, Y: np.ndarray, hours: np.ndarray, grid_np: np.ndarray, clim: np.ndarray) -> "SynopticPixelRidge":
        self.clim = clim.astype(np.float32)
        lag_ids = (LAG_M24_IDX, LAG_M3_IDX, LAG_M1_IDX, CENTER_IDX, LAG_P1_IDX, LAG_P3_IDX)
        local = self._interp_lags(W, grid_np, lag_ids)
        shared = self._build_shared(W, hours, fit_pca=True)

        N, P, fl = local.shape
        fs = shared.shape[1]
        F_tot = fl + fs + 1
        targets = (Y - self.clim[hours]).reshape(N, P, 4).astype(np.float32)

        self.feat_mean = np.empty((P, F_tot - 1), dtype=np.float32)
        self.feat_std = np.empty((P, F_tot - 1), dtype=np.float32)
        self.coef = np.empty((P, F_tot, 4), dtype=np.float32)

        reg = np.eye(F_tot, dtype=np.float32) * float(self.alpha_frac * N)
        reg[-1, -1] = 1e-4

        for start in range(0, P, 128):
            end = min(P, start + 128)
            loc_t = local[:, start:end, :].transpose(1, 0, 2)
            sh_b = np.broadcast_to(shared[None], (end - start, N, fs))
            X_blk = np.concatenate([loc_t, sh_b], axis=-1)
            mu = X_blk.mean(axis=1, keepdims=True)
            sd = np.clip(X_blk.std(axis=1, keepdims=True), 1e-3, None)
            self.feat_mean[start:end] = mu[:, 0, :]
            self.feat_std[start:end] = sd[:, 0, :]
            Xn = (X_blk - mu) / sd
            ones = np.ones((end - start, N, 1), dtype=np.float32)
            Xd = np.concatenate([Xn, ones], axis=-1)
            Xt = Xd.swapaxes(1, 2)
            Y_blk = targets[:, start:end, :].transpose(1, 0, 2)
            self.coef[start:end] = np.linalg.solve(Xt @ Xd + reg[None], Xt @ Y_blk)
        return self

    def predict(self, W: np.ndarray, hours: np.ndarray, grid_np: np.ndarray) -> np.ndarray:
        lag_ids = (LAG_M24_IDX, LAG_M3_IDX, LAG_M1_IDX, CENTER_IDX, LAG_P1_IDX, LAG_P3_IDX)
        local = self._interp_lags(W, grid_np, lag_ids)
        shared = self._build_shared(W, hours, fit_pca=False)
        N, P, _ = local.shape
        out = np.empty((N, P, 4), dtype=np.float32)
        for start in range(0, P, 128):
            end = min(P, start + 128)
            loc_t = local[:, start:end, :].transpose(1, 0, 2)
            sh_b = np.broadcast_to(shared[None], (end - start, N, shared.shape[1]))
            X_blk = np.concatenate([loc_t, sh_b], axis=-1)
            Xn = (X_blk - self.feat_mean[start:end, None, :]) / self.feat_std[start:end, None, :]
            ones = np.ones((end - start, N, 1), dtype=np.float32)
            Xd = np.concatenate([Xn, ones], axis=-1)
            out[:, start:end, :] = (Xd @ self.coef[start:end]).transpose(1, 0, 2)
        return out.reshape(N, 70, 35, 4) + self.clim[hours]

    def save(self, path) -> None:
        np.savez_compressed(
            path,
            pca_mean=self.pca_mean,
            pca_comp=self.pca_comp,
            feat_mean=self.feat_mean,
            feat_std=self.feat_std,
            coef=self.coef,
            clim=self.clim,
        )


# ---------------------------------------------------------------------------
# Familia 6: SectorEOFMLP (Modos espaciales EOF por sector de altitud + MLP residual)
# ---------------------------------------------------------------------------

class _ResMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hid: int = 256, dropout: float = 0.22):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hid), nn.LayerNorm(hid), nn.GELU())
        self.b1 = nn.Sequential(nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout), nn.Linear(hid, hid))
        self.b2 = nn.Sequential(nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout), nn.Linear(hid, hid))
        self.head = nn.Linear(hid, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        h = h + 0.3 * self.b1(h)
        h = h + 0.3 * self.b2(h)
        return self.head(h)


class SectorEOFMLP:
    """Descompone el dominio 70x35 en 3 sectores de altitud (costa/valle, sierra, alta cordillera),
    extrae los top-K modos espaciales EOF de cada sector/variable y entrena un MLP residual
    desde los modos sinópticos PCA del campo GFS multi-hora (~10s en GPU).
    """

    def __init__(self, n_in_pca: int = 48, n_eof: int = 28, hid: int = 256, epochs: int = 45, seed: int = 42):
        self.n_in_pca = n_in_pca
        self.n_eof = n_eof
        self.hid = hid
        self.epochs = epochs
        self.seed = seed
        self.clim: np.ndarray | None = None
        self.x_mean: np.ndarray | None = None
        self.x_comp: np.ndarray | None = None
        self.f_mu: np.ndarray | None = None
        self.f_sd: np.ndarray | None = None
        self.sector_masks: list[np.ndarray] = []
        self.eofs: list[tuple[int, int, np.ndarray, np.ndarray]] = []  # (sec_i, var_i, basis(K,P_s), scale)
        self.mlp: _ResMLP | None = None

    def _build_synoptic_features(self, W: np.ndarray, hours: np.ndarray, fit: bool = False) -> np.ndarray:
        lag_ids = (LAG_M24_IDX, LAG_M3_IDX, CENTER_IDX, LAG_P3_IDX)
        flat = np.concatenate([W[:, li].reshape(len(W), -1) for li in lag_ids], axis=1).astype(np.float64)
        if fit:
            self.x_mean = flat.mean(axis=0, keepdims=True)
            centered = flat - self.x_mean
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            k = min(self.n_in_pca, vt.shape[0])
            self.x_comp = vt[:k].T.astype(np.float32)
        pcs = ((flat - self.x_mean) @ self.x_comp).astype(np.float32)
        ang1 = 2.0 * np.pi * hours / 24.0
        ang2 = 4.0 * np.pi * hours / 24.0
        is_00 = (hours == 0).astype(np.float32)
        hh = np.column_stack([np.sin(ang1), np.cos(ang1), np.sin(ang2), np.cos(ang2), is_00]).astype(np.float32)
        feats = np.concatenate([pcs, hh], axis=1)
        if fit:
            self.f_mu = feats.mean(axis=0, keepdims=True)
            self.f_sd = np.clip(feats.std(axis=0, keepdims=True), 1e-4, None)
        return ((feats - self.f_mu) / self.f_sd).astype(np.float32)

    def fit(
        self,
        W: np.ndarray,
        Y: np.ndarray,
        hours: np.ndarray,
        dem_norm: np.ndarray,
        clim: np.ndarray,
        device: torch.device,
        sample_weights: np.ndarray | None = None,
    ) -> "SectorEOFMLP":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.clim = clim.astype(np.float32)
        X_in = self._build_synoptic_features(W, hours, fit=True)

        # 3 sectores por cuantiles de elevación (costa/valles bajos, sierra media, alta cordillera)
        flat_dem = dem_norm.reshape(-1)
        q1, q2 = np.quantile(flat_dem, [1.0 / 3.0, 2.0 / 3.0])
        self.sector_masks = [
            flat_dem <= q1,
            (flat_dem > q1) & (flat_dem <= q2),
            flat_dem > q2,
        ]

        anom = (Y - self.clim[hours]).reshape(len(Y), 2450, 4).astype(np.float64)
        self.eofs = []
        coeff_blocks = []
        for s_i, mask in enumerate(self.sector_masks):
            for v_i in range(4):
                M = anom[:, mask, v_i]  # (N, P_s)
                k = min(self.n_eof, M.shape[0] - 1, M.shape[1])
                _, _, vt = np.linalg.svd(M, full_matrices=False)
                basis = vt[:k].astype(np.float32)  # (k, P_s)
                c = (M @ basis.T).astype(np.float32)  # (N, k)
                sc = float(np.sqrt(np.mean(c ** 2)) + 1e-4)
                self.eofs.append((s_i, v_i, basis, np.float32(sc)))
                coeff_blocks.append(c / sc)

        Y_eof = np.concatenate(coeff_blocks, axis=1).astype(np.float32)  # (N, total_eof)
        self.mlp = _ResMLP(X_in.shape[1], Y_eof.shape[1], hid=self.hid, dropout=0.22).to(device)
        opt = torch.optim.AdamW(self.mlp.parameters(), lr=2e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=1e-4)

        X_t = torch.from_numpy(X_in).to(device)
        Y_t = torch.from_numpy(Y_eof).to(device)
        W_t = torch.from_numpy(sample_weights.astype(np.float32)).to(device) if sample_weights is not None else None
        rng = np.random.RandomState(self.seed)
        order = np.arange(len(X_in))
        bs = min(64, max(8, len(X_in) // 8))

        self.mlp.train()
        for _ in range(self.epochs):
            rng.shuffle(order)
            for s in range(0, len(order), bs):
                b = order[s : s + bs]
                pred = self.mlp(X_t[b])
                sq = (pred - Y_t[b]).pow(2).mean(dim=1)
                loss = (sq * W_t[b]).mean() if W_t is not None else sq.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.mlp.parameters(), 1.0)
                opt.step()
            sched.step()
        self.mlp.eval()
        return self

    @torch.inference_mode()
    def predict(self, W: np.ndarray, hours: np.ndarray, device: torch.device) -> np.ndarray:
        X_in = self._build_synoptic_features(W, hours, fit=False)
        X_t = torch.from_numpy(X_in).to(device)
        self.mlp.eval()
        preds = []
        for s in range(0, len(X_t), 256):
            preds.append(self.mlp(X_t[s : s + 256]).cpu().numpy())
        Y_eof = np.concatenate(preds, axis=0)

        out = np.zeros((len(W), 2450, 4), dtype=np.float32)
        col = 0
        for s_i, v_i, basis, sc in self.eofs:
            k = basis.shape[0]
            c = Y_eof[:, col : col + k] * float(sc)
            out[:, self.sector_masks[s_i], v_i] = c @ basis
            col += k
        return out.reshape(len(W), 70, 35, 4) + self.clim[hours]

    def save(self, path) -> None:
        torch.save(
            {
                "state_dict": self.mlp.state_dict(),
                "in_dim": self.f_mu.shape[1],
                "out_dim": sum(b.shape[0] for _, _, b, _ in self.eofs),
                "hid": self.hid,
                "clim": self.clim,
                "x_mean": self.x_mean,
                "x_comp": self.x_comp,
                "f_mu": self.f_mu,
                "f_sd": self.f_sd,
                "sector_masks": self.sector_masks,
                "eofs": self.eofs,
            },
            path,
        )


def create_model(family: str, buffers: dict[str, torch.Tensor], fast_cpu: bool = False) -> BaseApuCastV4:
    common = dict(
        grid=buffers["grid"],
        topo=buffers["topo"],
        dz_dx_u=buffers["dz_dx_u"],
        dz_dy_u=buffers["dz_dy_u"],
        mu_x=buffers["mu_x"],
        sd_x=buffers["sd_x"],
        clim=buffers["clim"],
        anom_sd=buffers["anom_sd"],
    )
    if family == "resunet":
        return ResUNetMultiStep(**common, base_ch=24 if fast_cpu else 44, dropout=0.08)
    if family == "fno":
        return FNO2DResNet(**common, width=32 if fast_cpu else 48, n_blocks=3 if fast_cpu else 4, dropout=0.08)
    if family == "convgru":
        return TemporalConvGRUNet(**common, hid_ch=24 if fast_cpu else 36, dec_ch=32 if fast_cpu else 56, dropout=0.08)
    if family == "wind_spec":
        return WindSpecialistNet(**common, base_ch=24 if fast_cpu else 44, dropout=0.08)
    raise ValueError(f"Familia neuronal desconocida: {family}")
