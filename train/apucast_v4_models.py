"""ApuCast v4.1: Cuatro familias diversas (EDSR sin GroupNorm + FiLM espacial + FNO32 + ConvGRU + SynopticPixelRidge).

Mejoras clave sobre v4.0:
  - Sin GroupNorm (principio EDSR de superresolución): preserva exactamente el offset
    térmico/húmedo sinóptico (recupera T y evita borrar enfriamiento estacional).
  - SpatialFiLM por píxel (70x35): las 2,450 celdas son siempre las mismas coordenadas
    fijas de la Cordillera Blanca; cada píxel aprende su propia ganancia y sesgo de valle.
  - Base híbrida aprendida (GFS_interp vs climatología) en TODAS las familias neuronales.
  - SpectralConv2d en float32 puro (sin warning ComplexHalf y más rápido en T4).
  - SynopticPixelRidge (4.ª familia no-neuronal): transferencia lineal regularizada por
    píxel usando GFS local multi-hora + PCA sinóptico del campo 17x13 + armónicos diurnos.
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
    interpolate_gfs_to_wrf,
)

LAG_M3_IDX = LAGS.index(-3)
LAG_P3_IDX = LAGS.index(3)
LAG_M1_IDX = LAGS.index(-1)
LAG_P1_IDX = LAGS.index(1)


# ---------------------------------------------------------------------------
# Pérdida alineada directamente con Kaggle (Skill Score) + EMA
# ---------------------------------------------------------------------------

class SkillScoreLoss(nn.Module):
    """Optimiza directamente mean_v(sqrt(MSE_v + eps) / clim_rmse_v)."""

    def __init__(self, clim_rmse: torch.Tensor, grad_weight: float = 0.0, eps: float = 1e-6):
        super().__init__()
        self.register_buffer("clim_rmse", clim_rmse.float().view(4))
        self.grad_weight = grad_weight
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred.float() - target.float()
        mse_var = (diff * diff).mean(dim=(0, 1, 2))
        rmse_var = torch.sqrt(mse_var + self.eps)
        loss = (rmse_var / self.clim_rmse).mean()
        if self.grad_weight > 0.0:
            dy_p = pred[:, 1:, :, :] - pred[:, :-1, :, :]
            dy_t = target[:, 1:, :, :] - target[:, :-1, :, :]
            dx_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
            dx_t = target[:, :, 1:, :] - target[:, :, :-1, :]
            g_loss = (
                torch.sqrt(((dy_p - dy_t) ** 2).mean(dim=(0, 1, 2)) + self.eps) / self.clim_rmse
                + torch.sqrt(((dx_p - dx_t) ** 2).mean(dim=(0, 1, 2)) + self.eps) / self.clim_rmse
            ).mean() * 0.5
            loss = loss + self.grad_weight * g_loss
        return loss


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.99):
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
# Bloques EDSR sin normalización espacial + FiLM geográfico
# ---------------------------------------------------------------------------

def _hour_harmonics(h: torch.Tensor, H: int, W: int) -> torch.Tensor:
    ang1 = 2.0 * math.pi * h / 24.0
    ang2 = 4.0 * math.pi * h / 24.0
    hh = torch.stack([torch.sin(ang1), torch.cos(ang1), torch.sin(ang2), torch.cos(ang2)], dim=1)
    return hh[:, :, None, None].expand(-1, 4, H, W)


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
    """Bloque residual SIN GroupNorm/BatchNorm (estilo EDSR) + LayerScale + SE.

    Preserva la media espacial (offset térmico y de humedad sinóptico) sin distorsión.
    """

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
    """Modulación afín aprendida por píxel geográfico (70x35)."""

    def __init__(self, ch: int, H: int = 70, W: int = 35):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, ch, H, W))
        self.beta = nn.Parameter(torch.zeros(1, ch, H, W))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + 0.1 * self.gamma) + self.beta


class ConvNeXtNoNormBlock(nn.Module):
    """ConvNeXt 2D sin normalización espacial (preserva DC offset)."""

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
    """Convolución espectral 2D en float32 puro (sin warning ComplexHalf)."""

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
            xf = x.float()
            x_ft = torch.fft.rfft2(xf, norm="ortho")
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
# Clase base común con base híbrida aprendida (GFS_interp vs climatología)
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
        # Peso aprendido por variable entre GFS interpolado y climatología horaria
        self.alpha_logit = nn.Parameter(torch.zeros(1, 1, 1, 4))

    def _build_fine_context(self, x_raw: torch.Tensor, h_idx: torch.Tensor):
        B = x_raw.shape[0]
        gfs_t = interpolate_gfs_to_wrf(x_raw[:, CENTER_IDX], self.grid)
        gfs_m3 = interpolate_gfs_to_wrf(x_raw[:, LAG_M3_IDX], self.grid)
        gfs_p3 = interpolate_gfs_to_wrf(x_raw[:, LAG_P3_IDX], self.grid)
        dyn = compute_dynamic_physics_maps(
            gfs_t, gfs_m3, gfs_p3, self.dz_dx_u, self.dz_dy_u, self.mu_x, self.sd_x
        )  # (B, 16, 70, 35)
        topo = self.topo.unsqueeze(0).expand(B, -1, -1, -1)
        hh = _hour_harmonics(h_idx.float(), 70, 35)
        return gfs_t, torch.cat([dyn, topo, hh], dim=1)  # (B, 32, 70, 35)

    def _hybrid_base(self, gfs_t: torch.Tensor, h_idx: torch.Tensor) -> torch.Tensor:
        alpha = torch.sigmoid(self.alpha_logit)
        return alpha * gfs_t + (1.0 - alpha) * self.clim[h_idx]


# ---------------------------------------------------------------------------
# Familia 1: ResUNetSE (EDSR sin GroupNorm + FiLM espacial + cabezas duales)
# ---------------------------------------------------------------------------

class ResUNetSE(BaseApuCastV4):
    def __init__(self, *args, base_ch: int = 40, dropout: float = 0.08, **kwargs):
        super().__init__(*args, **kwargs)
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 3
        coarse_in = self.n_lags * 4 + 4

        self.coarse_enc = nn.Sequential(
            EDSRBlock(coarse_in, c1, dropout=dropout),
            EDSRBlock(c1, c1, dropout=dropout),
        )
        self.static_emb = nn.Parameter(torch.zeros(1, 8, 70, 35))

        in_fine = c1 + 32 + 8
        self.enc1 = EDSRBlock(in_fine, c1, dropout=dropout)
        self.film1 = SpatialFiLM(c1)
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.enc2 = EDSRBlock(c2, c2, dropout=dropout)
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.bottleneck = nn.Sequential(
            EDSRBlock(c3, c3, dropout=dropout),
            EDSRBlock(c3, c3, dropout=dropout, dilation=2),
        )
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = EDSRBlock(c2 + c2, c2, dropout=dropout)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = EDSRBlock(c1 + c1, c1, dropout=dropout)

        # Ambas cabezas reciben acceso directo a los 12 canales de topografía + 4 de GFS_norm
        self.head_thermo = nn.Sequential(
            EDSRBlock(c1 + 16, c1, dropout=0.0),
            nn.Conv2d(c1, 2, 1),
        )
        self.head_wind = nn.Sequential(
            EDSRBlock(c1 + 16, c1, dropout=0.0),
            nn.Conv2d(c1, 2, 1),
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
# Familia 2: FNO2DResNet (Fourier Neural Operator 32-bit + ConvNeXt sin Norm + FiLM)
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
        coarse_in = self.n_lags * 4 + 4
        self.coarse_enc = nn.Sequential(
            nn.Conv2d(coarse_in, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GELU(),
        )
        self.static_emb = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.stem = nn.Sequential(nn.Conv2d(width + 32 + 8, width, 1), nn.GELU())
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
# Familia 3: TemporalConvGRUNet (Bidirectional ConvGRU + Dilated EDSR + FiLM)
# ---------------------------------------------------------------------------

class TemporalConvGRUNet(BaseApuCastV4):
    def __init__(self, *args, hid_ch: int = 36, dec_ch: int = 56, dropout: float = 0.08, **kwargs):
        super().__init__(*args, **kwargs)
        self.fwd_cell = ConvGRUCell(4 + 4, hid_ch)
        self.bwd_cell = ConvGRUCell(4 + 4, hid_ch)
        self.static_emb = nn.Parameter(torch.zeros(1, 8, 70, 35))

        in_dec = hid_ch * 2 + 32 + 8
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
# Familia 4: SynopticPixelRidge (Modelo cerrado por píxel — diversidad no-neuronal)
# ---------------------------------------------------------------------------

class SynopticPixelRidge:
    """Ajusta una transferencia lineal Ridge independiente para cada uno de los 2,450 píxeles.

    Features por píxel:
      - GFS local interpolado en t-3, t-1, t, t+1, t+3 (20)
      - Modos PCA sinópticos top-K del campo global 17x13 en t (K=20)
      - Armónicos diurnos sin/cos(24h), sin/cos(12h) (4)
      - Constante (1)
    Corre en ~3-5 segundos y captura desvíos locales de viento (U, V) exactos por valle.
    """

    def __init__(self, n_pca: int = 20, alpha_frac: float = 0.08):
        self.n_pca = n_pca
        self.alpha_frac = alpha_frac
        self.pca_mean: np.ndarray | None = None
        self.pca_comp: np.ndarray | None = None
        self.feat_mean: np.ndarray | None = None
        self.feat_std: np.ndarray | None = None
        self.coef: np.ndarray | None = None  # (2450, F, 4)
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
                parts.append(fine.flatten(2).permute(0, 2, 1).numpy())  # (B, 2450, 4)
            chunks.append(np.concatenate(parts, axis=-1))  # (B, 2450, 4*len(lags))
        return np.concatenate(chunks, axis=0).astype(np.float32)

    def _build_shared(self, W: np.ndarray, hours: np.ndarray, fit_pca: bool = False) -> np.ndarray:
        flat = W[:, CENTER_IDX].reshape(len(W), -1).astype(np.float64)
        if fit_pca:
            self.pca_mean = flat.mean(axis=0, keepdims=True)
            centered = flat - self.pca_mean
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            k = min(self.n_pca, vt.shape[0])
            self.pca_comp = vt[:k].T.astype(np.float32)  # (884, K)
        pcs = ((flat - self.pca_mean) @ self.pca_comp).astype(np.float32)
        ang1 = 2.0 * np.pi * hours / 24.0
        ang2 = 4.0 * np.pi * hours / 24.0
        hh = np.column_stack([np.sin(ang1), np.cos(ang1), np.sin(ang2), np.cos(ang2)]).astype(np.float32)
        return np.concatenate([pcs, hh], axis=1)  # (N, K+4)

    def fit(self, W: np.ndarray, Y: np.ndarray, hours: np.ndarray, grid_np: np.ndarray, clim: np.ndarray) -> "SynopticPixelRidge":
        self.clim = clim.astype(np.float32)
        lag_ids = (LAG_M3_IDX, LAG_M1_IDX, CENTER_IDX, LAG_P1_IDX, LAG_P3_IDX)
        local = self._interp_lags(W, grid_np, lag_ids)  # (N, 2450, 20)
        shared = self._build_shared(W, hours, fit_pca=True)  # (N, K+4)

        N, P, fl = local.shape
        fs = shared.shape[1]
        F_tot = fl + fs + 1
        targets = (Y - self.clim[hours]).reshape(N, P, 4).astype(np.float32)

        self.feat_mean = np.empty((P, F_tot - 1), dtype=np.float32)
        self.feat_std = np.empty((P, F_tot - 1), dtype=np.float32)
        self.coef = np.empty((P, F_tot, 4), dtype=np.float32)

        reg = np.eye(F_tot, dtype=np.float32) * float(self.alpha_frac * N)
        reg[-1, -1] = 1e-4  # no penalizar el intercepto

        for start in range(0, P, 128):
            end = min(P, start + 128)
            loc_t = local[:, start:end, :].transpose(1, 0, 2)  # (B_p, N, fl)
            sh_b = np.broadcast_to(shared[None], (end - start, N, fs))
            X_blk = np.concatenate([loc_t, sh_b], axis=-1)
            mu = X_blk.mean(axis=1, keepdims=True)
            sd = np.clip(X_blk.std(axis=1, keepdims=True), 1e-3, None)
            self.feat_mean[start:end] = mu[:, 0, :]
            self.feat_std[start:end] = sd[:, 0, :]
            Xn = (X_blk - mu) / sd
            ones = np.ones((end - start, N, 1), dtype=np.float32)
            Xd = np.concatenate([Xn, ones], axis=-1)  # (B_p, N, F_tot)
            Xt = Xd.swapaxes(1, 2)
            Y_blk = targets[:, start:end, :].transpose(1, 0, 2)  # (B_p, N, 4)
            self.coef[start:end] = np.linalg.solve(Xt @ Xd + reg[None], Xt @ Y_blk)
        return self

    def predict(self, W: np.ndarray, hours: np.ndarray, grid_np: np.ndarray) -> np.ndarray:
        lag_ids = (LAG_M3_IDX, LAG_M1_IDX, CENTER_IDX, LAG_P1_IDX, LAG_P3_IDX)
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
            n_pca=np.array([self.n_pca]),
            alpha_frac=np.array([self.alpha_frac]),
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
        return ResUNetSE(**common, base_ch=24 if fast_cpu else 40, dropout=0.08)
    if family == "fno":
        return FNO2DResNet(**common, width=32 if fast_cpu else 48, n_blocks=3 if fast_cpu else 4, dropout=0.08)
    if family == "convgru":
        return TemporalConvGRUNet(**common, hid_ch=24 if fast_cpu else 36, dec_ch=32 if fast_cpu else 56, dropout=0.08)
    raise ValueError(f"Familia neuronal desconocida: {family}")
