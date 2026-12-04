"""ApuCast v4.2: Cinco familias diversas (ResUNetAttn + FNO32 + ConvGRU + PixelLightGBM + SynopticPixelRidge).

Novedades v4.2:
  - ResUNetAttn: agrega Multi-Head Self-Attention 2D en el bottleneck (18x9 = 162 tokens,
    truco ganador de ClimSim) para conectar directamente la costa del Pacífico con las cumbres.
  - SkillScoreLoss con soporte de sample_weights temporales (adaptación a invierno jul-ago)
    + término auxiliar vectorial de velocidad de viento |V| para evitar aplanamiento de ráfagas.
  - PixelLightGBM (5.ª familia no-neuronal): GBDT por variable sobre 30 features físicos
    y topográficos (diversidad no lineal complementaria a las redes y a Ridge).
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
    VARS,
    compute_dynamic_physics_maps,
    interpolate_gfs_to_wrf,
)

LAG_M24_IDX = LAGS.index(-24)
LAG_M3_IDX = LAGS.index(-3)
LAG_P3_IDX = LAGS.index(3)
LAG_M1_IDX = LAGS.index(-1)
LAG_P1_IDX = LAGS.index(1)

DYN_CH = 21  # Canales de compute_dynamic_physics_maps
HOUR_CH = 13  # 4 armónicos diurnos + 1 flag is_00utc (WRF restart) + 8 embedding horario
CTX_CH = DYN_CH + 12 + HOUR_CH  # 21 dinámicos + 12 topografía + 13 temporales = 46
TAB_CH = DYN_CH + 12 + 5  # Para LightGBM: 21 dinámicos + 12 topo + 4 armónicos + 1 is_00utc = 38


# ---------------------------------------------------------------------------
# Pérdida alineada directamente con Kaggle + auxiliar vectorial viento + recency
# ---------------------------------------------------------------------------

class SkillScoreLoss(nn.Module):
    """Optimiza mean_v(RMSE_v / clim_rmse_v) ponderado opcionalmente por recencia temporal
    + pérdida auxiliar sobre la magnitud del viento |V| = sqrt(U^2 + V^2)."""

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
        diff = pred.float() - target.float()  # (B, 70, 35, 4)
        sq = diff * diff
        if sample_weights is not None:
            w = sample_weights.float().view(-1, 1, 1, 1)
            w = w / (w.mean() + 1e-8)
            mse_var = (sq * w).mean(dim=(0, 1, 2))
        else:
            mse_var = sq.mean(dim=(0, 1, 2))
        rmse_var = torch.sqrt(mse_var + self.eps)
        loss = (rmse_var / self.clim_rmse).mean()

        if self.wind_speed_weight > 0.0:
            ws_p = torch.sqrt(pred[..., 2].float() ** 2 + pred[..., 3].float() ** 2 + 1e-4)
            ws_t = torch.sqrt(target[..., 2].float() ** 2 + target[..., 3].float() ** 2 + 1e-4)
            ws_sq = (ws_p - ws_t) ** 2
            if sample_weights is not None:
                ws_mse = (ws_sq * sample_weights.float().view(-1, 1, 1)).mean()
            else:
                ws_mse = ws_sq.mean()
            ws_denom = 0.5 * (self.clim_rmse[2] + self.clim_rmse[3])
            loss = loss + self.wind_speed_weight * (torch.sqrt(ws_mse + self.eps) / ws_denom)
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
# Bloques EDSR sin normalización espacial + FiLM geográfico + Bottleneck Attention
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
    """Multi-Head Self-Attention 2D en el bottleneck (18x9 = 162 tokens) con LayerScale."""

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
        tokens = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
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
# Clase base común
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
        # Embedding horario aprendido (captura la discontinuidad del restart WRF a las 00 UTC)
        self.hour_emb = nn.Embedding(24, 8)
        nn.init.normal_(self.hour_emb.weight, std=0.02)

    def _hour_map(self, h_idx: torch.Tensor, H: int, W: int) -> torch.Tensor:
        hh = _hour_harmonics(h_idx.float(), H, W)  # (B, 5, H, W) con is_00utc
        emb = self.hour_emb(h_idx)[:, :, None, None].expand(-1, 8, H, W)
        return torch.cat([hh, emb], dim=1)  # (B, 13, H, W)

    def _build_fine_context(self, x_raw: torch.Tensor, h_idx: torch.Tensor):
        B = x_raw.shape[0]
        gfs_t, dyn = compute_dynamic_physics_maps(
            x_raw, self.grid, self.dz_dx_u, self.dz_dy_u, self.mu_x, self.sd_x
        )  # (B, 21, 70, 35)
        topo = self.topo.unsqueeze(0).expand(B, -1, -1, -1)
        hm = self._hour_map(h_idx, 70, 35)  # (B, 13, 70, 35)
        return gfs_t, torch.cat([dyn, topo, hm], dim=1)  # (B, 46, 70, 35)

    def _hybrid_base(self, gfs_t: torch.Tensor, h_idx: torch.Tensor) -> torch.Tensor:
        alpha = torch.sigmoid(self.alpha_logit)
        return alpha * gfs_t + (1.0 - alpha) * self.clim[h_idx]


# ---------------------------------------------------------------------------
# Familia 1: ResUNetSE + Bottleneck Multi-Head Self-Attention (ClimSim trick)
# ---------------------------------------------------------------------------

class ResUNetSE(BaseApuCastV4):
    def __init__(self, *args, base_ch: int = 44, dropout: float = 0.08, **kwargs):
        super().__init__(*args, **kwargs)
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 3
        coarse_in = self.n_lags * 4 + 5

        self.coarse_enc = nn.Sequential(
            EDSRBlock(coarse_in, c1, dropout=dropout),
            EDSRBlock(c1, c1, dropout=dropout),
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

        self.head_thermo = nn.Sequential(EDSRBlock(c1 + 16, c1, dropout=0.0), nn.Conv2d(c1, 2, 1))
        self.head_wind = nn.Sequential(EDSRBlock(c1 + 16, c1, dropout=0.0), nn.Conv2d(c1, 2, 1))

    def forward(self, x_raw: torch.Tensor, h_idx: torch.Tensor) -> torch.Tensor:
        B = x_raw.shape[0]
        x_norm = (x_raw - self.mu_x) / self.sd_x
        x_flat = x_norm.permute(0, 1, 4, 2, 3).reshape(B, self.n_lags * 4, 17, 13)
        f_coarse = self.coarse_enc(torch.cat([x_flat, _hour_harmonics(h_idx.float(), 17, 13)], dim=1))
        f_up = F.grid_sample(
            f_coarse, self.grid.expand(B, -1, -1, -1), mode="bilinear", align_corners=True, padding_mode="border"
        )

        gfs_t, fine_ctx = self._build_fine_context(x_raw, h_idx)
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
        out_rh_t = self.head_thermo(skip_phys)
        out_u_v = self.head_wind(skip_phys)
        delta = torch.cat([out_rh_t, out_u_v], dim=1).permute(0, 2, 3, 1) * self.anom_sd
        return self._hybrid_base(gfs_t, h_idx) + delta


# ---------------------------------------------------------------------------
# Familia 2: FNO2DResNet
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
        coarse_in = self.n_lags * 4 + 5
        self.coarse_enc = nn.Sequential(
            nn.Conv2d(coarse_in, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GELU(),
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
        x_norm = (x_raw - self.mu_x) / self.sd_x
        x_flat = x_norm.permute(0, 1, 4, 2, 3).reshape(B, self.n_lags * 4, 17, 13)
        f_coarse = self.coarse_enc(torch.cat([x_flat, _hour_harmonics(h_idx.float(), 17, 13)], dim=1))
        f_up = F.grid_sample(
            f_coarse, self.grid.expand(B, -1, -1, -1), mode="bilinear", align_corners=True, padding_mode="border"
        )

        gfs_t, fine_ctx = self._build_fine_context(x_raw, h_idx)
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
        self.static_emb = nn.Parameter(torch.zeros(1, 8, 70, 35))

        in_dec = hid_ch * 2 + CTX_CH + 8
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

        f_coarse = torch.cat([hf_center, hb_center], dim=1)
        f_up = F.grid_sample(
            f_coarse, self.grid.expand(B, -1, -1, -1), mode="bilinear", align_corners=True, padding_mode="border"
        )

        gfs_t, fine_ctx = self._build_fine_context(x_raw, h_idx)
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
# Familia 4: SynopticPixelRidge (lineal por píxel con PCA sinóptico + t-24)
# ---------------------------------------------------------------------------

class SynopticPixelRidge:
    def __init__(self, n_pca: int = 24, alpha_frac: float = 0.08):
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
                x = torch.from_numpy(w_sub[:, li]).permute(0, 3, 1, 2)
                fine = F.grid_sample(x, grid_t.expand(len(x), -1, -1, -1), align_corners=True, padding_mode="border")
                parts.append(fine.flatten(2).permute(0, 2, 1).numpy())
            chunks.append(np.concatenate(parts, axis=-1))
        return np.concatenate(chunks, axis=0).astype(np.float32)

    def _build_shared(self, W: np.ndarray, hours: np.ndarray, fit_pca: bool = False) -> np.ndarray:
        flat = W[:, CENTER_IDX].reshape(len(W), -1).astype(np.float64)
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
        local = self._interp_lags(W, grid_np, lag_ids)  # (N, 2450, 24)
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
# Familia 5: PixelLightGBM (GBDT no-lineal por variable — diversidad tabular)
# ---------------------------------------------------------------------------

class PixelLightGBM:
    """Entrena 4 LGBMRegressor (uno por variable) sobre 37 features físicos/topográficos por píxel.

    Submuestrea hasta max_rows pares (hora, píxel) para entrenar en ~25-40s con máxima
    diversidad no lineal frente a las redes neuronales (estilo 8-AI-Latam + ClimSim).
    """

    def __init__(self, max_rows: int = 240_000, n_estimators: int = 450, num_leaves: int = 63, seed: int = 42):
        self.max_rows = max_rows
        self.n_estimators = n_estimators
        self.num_leaves = num_leaves
        self.seed = seed
        self.models: dict[str, object] = {}
        self.clim: np.ndarray | None = None
        self.mu_x: np.ndarray | None = None
        self.sd_x: np.ndarray | None = None

    @staticmethod
    def _extract_batch_features(
        W_batch: np.ndarray,
        h_batch: np.ndarray,
        grid_t: torch.Tensor,
        topo_np: np.ndarray,
        dz_dx_t: torch.Tensor,
        dz_dy_t: torch.Tensor,
        mu_t: torch.Tensor,
        sd_t: torch.Tensor,
    ) -> np.ndarray:
        """Devuelve (B, 70*35, 37) float32 con los mismos 37 features físicos que las redes."""
        x_t = torch.from_numpy(W_batch)
        _, dyn = compute_dynamic_physics_maps(x_t, grid_t, dz_dx_t, dz_dy_t, mu_t, sd_t)  # (B, 21, 70, 35)
        B = len(W_batch)
        dyn_np = dyn.permute(0, 2, 3, 1).reshape(B, 2450, DYN_CH).numpy()
        topo_flat = np.broadcast_to(topo_np.transpose(1, 2, 0).reshape(1, 2450, 12), (B, 2450, 12))
        ang1 = 2.0 * np.pi * h_batch / 24.0
        ang2 = 4.0 * np.pi * h_batch / 24.0
        is_00 = (h_batch == 0).astype(np.float32)
        hh = np.stack([np.sin(ang1), np.cos(ang1), np.sin(ang2), np.cos(ang2), is_00], axis=1).astype(np.float32)
        hh_b = np.broadcast_to(hh[:, None, :], (B, 2450, 5))
        return np.concatenate([dyn_np, topo_flat, hh_b], axis=-1).astype(np.float32)

    def fit(
        self,
        W: np.ndarray,
        Y: np.ndarray,
        hours: np.ndarray,
        grid_np: np.ndarray,
        topo_np: np.ndarray,
        dz_dx_np: np.ndarray,
        dz_dy_np: np.ndarray,
        clim: np.ndarray,
        sample_weights: np.ndarray | None = None,
    ) -> "PixelLightGBM":
        import lightgbm as lgb

        self.clim = clim.astype(np.float32)
        self.mu_x = W[:, CENTER_IDX].mean(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
        self.sd_x = np.clip(W[:, CENTER_IDX].std(axis=(0, 1, 2), dtype=np.float64), 1e-4, None).astype(np.float32)

        grid_t = torch.from_numpy(grid_np)
        dz_dx_t = torch.from_numpy(dz_dx_np)
        dz_dy_t = torch.from_numpy(dz_dy_np)
        mu_t = torch.from_numpy(self.mu_x)
        sd_t = torch.from_numpy(self.sd_x)

        rng = np.random.default_rng(self.seed)
        N = len(W)
        pixels_per_hour = max(32, min(2450, self.max_rows // max(1, N)))
        X_parts, Y_parts, W_parts = [], [], []
        for s in range(0, N, 64):
            e = min(N, s + 64)
            feats = self._extract_batch_features(
                W[s:e], hours[s:e], grid_t, topo_np, dz_dx_t, dz_dy_t, mu_t, sd_t
            )
            anom = (Y[s:e] - self.clim[hours[s:e]]).reshape(e - s, 2450, 4)
            pix_idx = rng.choice(2450, size=pixels_per_hour, replace=False) if pixels_per_hour < 2450 else np.arange(2450)
            X_parts.append(feats[:, pix_idx, :].reshape(-1, TAB_CH))
            Y_parts.append(anom[:, pix_idx, :].reshape(-1, 4))
            if sample_weights is not None:
                wb = np.repeat(sample_weights[s:e], len(pix_idx))
                W_parts.append(wb)

        X_tr = np.concatenate(X_parts, axis=0)
        Y_tr = np.concatenate(Y_parts, axis=0)
        sw = np.concatenate(W_parts, axis=0) if W_parts else None

        for v_idx, v_name in enumerate(VARS):
            reg = lgb.LGBMRegressor(
                n_estimators=self.n_estimators,
                learning_rate=0.06,
                num_leaves=self.num_leaves,
                subsample_for_bin=100_000,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                min_child_samples=40,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=self.seed + v_idx,
                n_jobs=-1,
                verbose=-1,
            )
            reg.fit(X_tr, Y_tr[:, v_idx], sample_weight=sw)
            self.models[v_name] = reg
        return self

    def predict(
        self,
        W: np.ndarray,
        hours: np.ndarray,
        grid_np: np.ndarray,
        topo_np: np.ndarray,
        dz_dx_np: np.ndarray,
        dz_dy_np: np.ndarray,
    ) -> np.ndarray:
        grid_t = torch.from_numpy(grid_np)
        dz_dx_t = torch.from_numpy(dz_dx_np)
        dz_dy_t = torch.from_numpy(dz_dy_np)
        mu_t = torch.from_numpy(self.mu_x)
        sd_t = torch.from_numpy(self.sd_x)

        N = len(W)
        out = np.empty((N, 2450, 4), dtype=np.float32)
        for s in range(0, N, 64):
            e = min(N, s + 64)
            feats = self._extract_batch_features(
                W[s:e], hours[s:e], grid_t, topo_np, dz_dx_t, dz_dy_t, mu_t, sd_t
            )
            flat = feats.reshape(-1, TAB_CH)
            for v_idx, v_name in enumerate(VARS):
                out[s:e, :, v_idx] = self.models[v_name].predict(flat).reshape(e - s, 2450)
        return out.reshape(N, 70, 35, 4) + self.clim[hours]

    def save(self, path) -> None:
        import joblib

        joblib.dump(
            {
                "models": self.models,
                "clim": self.clim,
                "mu_x": self.mu_x,
                "sd_x": self.sd_x,
            },
            path,
            compress=3,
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
        return ResUNetSE(**common, base_ch=24 if fast_cpu else 44, dropout=0.08)
    if family == "fno":
        return FNO2DResNet(**common, width=32 if fast_cpu else 48, n_blocks=3 if fast_cpu else 4, dropout=0.08)
    if family == "convgru":
        return TemporalConvGRUNet(**common, hid_ch=24 if fast_cpu else 36, dec_ch=32 if fast_cpu else 56, dropout=0.08)
    raise ValueError(f"Familia neuronal desconocida: {family}")
