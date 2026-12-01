"""Models for the RGB-D edge -> cloud pipeline (CLOUD_EKF_EXPERIMENT_PLAN.md).

MeasureNet (cloud)
    A variable-length set of received RGB-D patches -> one per-frame
    measurement of the object: pixel centre (u, v), centre depth z, their
    standard deviations, and whether the object is among the patches at all.
    Velocity is not an output; a single frame carries none. The physics filter
    (cloud_ekf.BallEKF) recovers it from consecutive measurements.

EdgeSelector (edge)
    A 56x56 RGB-D thumbnail (+ the cloud's downlinked prediction of where the
    object will be) -> a softmax over the 196 patches plus one "absent" class.
    How many patches are sent is read off that softmax (smallest set holding
    a fraction tau of the mass), so the uplink budget follows the selector's
    own uncertainty: one patch when it is sure, more when it is not.

Both models put a softmax over patches at the centre, and in both it has a
concrete meaning that makes its entropy interpretable:

    MeasureNet   w_i = share of the object's pixels lying in received patch i.
                 The position is the first moment of w (soft-argmax), so
                 H(w) ~ 0 when the object sits inside one patch and ~log m when
                 it straddles m patches.
    EdgeSelector p_i = belief that the object is in patch i.
                 exp(H(p)) is the effective number of candidate patches, and
                 the adaptive budget K(tau) tracks it.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

RES, P, SIDE = 224, 16, 14
N_PATCH = SIDE * SIDE
FOCAL = (RES / 2.0) / math.tan(math.radians(58.0) / 2.0)   # head camera, fovy 58


# --------------------------------------------------------------------------- #
# pixels -> network input
# --------------------------------------------------------------------------- #

def patch_input(rgb_u8: torch.Tensor, depth_mm: torch.Tensor):
    """rgb (..., 16, 16, 3) uint8, depth (..., 16, 16) uint16-as-int32 mm ->
    (pix (..., 4, 16, 16) float, depth_m (..., 16, 16) float).

    Depth crosses the link as uint16 millimetres (512 B / patch), so the
    network only ever sees that quantisation, in training and in closed loop.
    """
    rgb = rgb_u8.float().div(255.0).sub(0.5)
    z = depth_mm.float().div(1000.0)
    zf = (z.clamp(0.0, 8.0) - 2.0) / 1.5
    pix = torch.cat((rgb.movedim(-1, -3), zf.unsqueeze(-3)), dim=-3)
    return pix, z


def entropy(w: torch.Tensor, valid: torch.Tensor | None = None, dim: int = -1):
    """Shannon entropy in nats; padded entries carry zero mass."""
    if valid is not None:
        w = w * valid
    return -(w * torch.log(w.clamp_min(1e-12))).sum(dim)


# --------------------------------------------------------------------------- #
# cloud: per-frame measurement
# --------------------------------------------------------------------------- #

class MeasureNet(nn.Module):
    def __init__(self, dim=128, depth=4, heads=4, mask_ch=24, ctx_ch=8):
        super().__init__()
        self.embed = nn.Linear(4 * P * P, dim)
        self.pos = nn.Parameter(torch.zeros(N_PATCH, dim))
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=2 * dim, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth,
                                            enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.score = nn.Linear(dim, 1)            # patch-level softmax logits
        self.found = nn.Linear(dim, 1)
        self.ctx = nn.Linear(dim, ctx_ch)
        # pixel-level object mask, per token, from its raw pixels + context
        self.mask_net = nn.Sequential(
            nn.Conv2d(4 + ctx_ch, mask_ch, 3, padding=1), nn.GELU(),
            nn.Conv2d(mask_ch, mask_ch, 3, padding=1), nn.GELU(),
            nn.Conv2d(mask_ch, mask_ch, 3, padding=1), nn.GELU(),
            nn.Conv2d(mask_ch, 1, 1))
        # (du, dv, depth offset, log sigma_uv, log sigma_z)
        self.readout = nn.Sequential(
            nn.Linear(dim + 5, 128), nn.GELU(), nn.Linear(128, 5))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        g = torch.arange(P, dtype=torch.float32) + 0.5 - P / 2.0
        self.register_buffer("grid", g, persistent=False)

    def forward(self, pix, depth_m, index, valid):
        """pix (B, K, 4, 16, 16), depth_m (B, K, 16, 16), index (B, K) long,
        valid (B, K) bool with at least one True per row."""
        B, K = index.shape
        x = self.embed(pix.flatten(2)) + self.pos[index]
        x = torch.cat((self.cls.expand(B, -1, -1), x), dim=1)
        pad = torch.cat((torch.zeros(B, 1, dtype=torch.bool, device=x.device), ~valid), 1)
        h = self.norm(self.blocks(x, src_key_padding_mask=pad))
        c, t = h[:, 0], h[:, 1:]

        logit = self.score(t).squeeze(-1).float().masked_fill(~valid, float("-inf"))
        w = torch.softmax(logit, dim=1)                                   # (B, K)

        ctx = self.ctx(t)[..., None, None].expand(-1, -1, -1, P, P)
        m_in = torch.cat((pix, ctx.to(pix.dtype)), dim=2).flatten(0, 1)
        mlog = self.mask_net(m_in).view(B, K, P, P).float()
        q = torch.sigmoid(mlog) * valid[..., None, None]

        # per-token mask statistics: soft pixel count, centroid offset, depth
        n = q.sum((-1, -2))
        dx = (q * self.grid).sum((-1, -2)) / (n + 1e-3)
        dy = (q * self.grid[:, None]).sum((-1, -2)) / (n + 1e-3)
        # surface depth: masked median, then the mean of the inliers around it.
        # A plain mask-weighted mean is wrecked by a single boundary pixel that
        # the mask includes but whose depth is the wall 3 m behind.
        hard = q > 0.5
        zf = depth_m.flatten(2)
        med = torch.nanmedian(torch.where(hard.flatten(2), zf, torch.nan), dim=2).values
        inl = (hard.flatten(2) & ((zf - med.unsqueeze(-1)).abs() < 0.06)).float()
        qi = q.flatten(2) * inl
        zt_mask = (qi * zf).sum(-1) / (qi.sum(-1) + 1e-6)
        zt = torch.where(qi.sum(-1) > 0.5, zt_mask, depth_m.mean((-1, -2)))

        col = (index % SIDE).float()
        row = torch.div(index, SIDE, rounding_mode="floor").float()
        u0 = (w * ((col + 0.5) * P + dx)).sum(1)
        v0 = (w * ((row + 0.5) * P + dy)).sum(1)
        zs = (w * zt).sum(1)

        n_tot = n.sum(1)
        H = entropy(w, valid)
        size = torch.sqrt(n_tot / math.pi) * zs / FOCAL      # apparent radius (m)
        feats = torch.stack((torch.log1p(n_tot), zs, size * 10.0, H,
                             (w * n).sum(1).log1p()), 1)
        r = self.readout(torch.cat((c.float(), feats), 1))
        u = u0 + 2.0 * torch.tanh(r[:, 0])
        v = v0 + 2.0 * torch.tanh(r[:, 1])
        z = zs + 0.02 + 0.06 * torch.sigmoid(r[:, 2])        # surface -> centre
        return {
            "uv": torch.stack((u, v), 1), "z": z,
            "log_sig_uv": r[:, 3].clamp(-3.0, 4.0),            # px
            "log_sig_z": (r[:, 4] - 5.0).clamp(-9.0, 0.0),     # m
            "found_logit": self.found(c).squeeze(-1).float(),
            "w": w, "patch_logit": logit, "entropy": H,
            "mask_logit": mlog, "n_pix": n_tot, "z_surface": zs,
        }


def uvz_to_camera(uv: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Pixel centre + z-depth -> MuJoCo camera frame (x right, y up, look -z)."""
    x = (uv[..., 0] - RES / 2.0) / FOCAL * z
    y = -(uv[..., 1] - RES / 2.0) / FOCAL * z
    return torch.stack((x, y, -z), -1)


# --------------------------------------------------------------------------- #
# edge: which patches to send
# --------------------------------------------------------------------------- #

LOW = 56


def low_input(low_rgb_u8, low_depth_mm, prior):
    """(B, 56, 56, 3) uint8, (B, 56, 56) mm, (B, 56, 56) prior in [0,1] or None
    -> (B, 5, 56, 56). Depth enters as inverse depth so near objects stand out
    and missing returns (0 mm) map to 0."""
    rgb = low_rgb_u8.float().div(255.0).sub(0.5).permute(0, 3, 1, 2)
    z = low_depth_mm.float().div(1000.0)
    inv = torch.where(z > 0.05, 1.0 / z.clamp_min(0.05), torch.zeros_like(z))
    if prior is None:
        prior = torch.zeros_like(z)
    return torch.cat((rgb, inv.unsqueeze(1), prior.unsqueeze(1)), 1)


class EdgeSelector(nn.Module):
    """Tiny CNN: 56x56x5 -> 196 patch logits + 1 absent logit (~10 MMAC)."""

    def __init__(self, ch=(16, 32, 32)):
        super().__init__()
        c1, c2, c3 = ch

        def cbr(i, o, s):
            return nn.Sequential(nn.Conv2d(i, o, 3, stride=s, padding=1, bias=False),
                                 nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.body = nn.Sequential(
            cbr(5, c1, 1), cbr(c1, c1, 1),         # 56
            cbr(c1, c2, 2),                        # 28
            cbr(c2, c3, 2),                        # 14  (one cell = one patch)
            cbr(c3, c3, 1), cbr(c3, c3, 1))
        self.score = nn.Conv2d(c3, 1, 1)
        self.absent = nn.Linear(c3, 1)

    def forward(self, x):
        h = self.body(x)
        s = self.score(h).flatten(1)                           # (B, 196)
        a = self.absent(h.amax((2, 3)))                        # (B, 1)
        return torch.cat((s, a), 1).float()                    # (B, 197)


def prior_map(uv: torch.Tensor, sigma: torch.Tensor, on: torch.Tensor):
    """Gaussian blob on the 56x56 thumbnail grid, peak 1, zero where ``on`` is
    False. uv and sigma in full-resolution pixels."""
    g = (torch.arange(LOW, device=uv.device, dtype=torch.float32) + 0.5) * (RES / LOW)
    du = (g[None, None, :] - uv[:, 0, None, None]) ** 2
    dv = (g[None, :, None] - uv[:, 1, None, None]) ** 2
    m = torch.exp(-(du + dv) / (2.0 * sigma[:, None, None] ** 2))
    return m * on[:, None, None]


def choose_patches(logits: torch.Tensor, mode: str, k: int = 4, tau: float = 0.95,
                   k_max: int = 16, absent_thresh: float = 0.5):
    """Selector logits (B, 197) -> list of LongTensor patch indices, plus the
    softmax over patches renormalised without the absent class, its entropy,
    and p(absent).

    mode "top":   the k most likely patches (fixed budget)
    mode "tau":   the smallest set holding >= tau of the patch mass, capped at
                  k_max; none when p(absent) > absent_thresh (adaptive budget)
    """
    p = torch.softmax(logits, 1)
    p_abs = p[:, -1]
    w = p[:, :-1] / (1.0 - p_abs).clamp_min(1e-6).unsqueeze(1)
    H = entropy(w)
    order = torch.argsort(w, dim=1, descending=True)
    out = []
    for b in range(len(w)):
        if mode == "top":
            sel = order[b, :k]
        else:
            if p_abs[b] > absent_thresh:
                sel = order[b, :0]
            else:
                cum = torch.cumsum(w[b, order[b]], 0)
                n = int((cum < tau).sum().item()) + 1
                sel = order[b, :min(n, k_max)]
        out.append(sel)
    return out, w, H, p_abs
