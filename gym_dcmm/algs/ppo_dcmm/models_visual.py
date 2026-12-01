"""Token-based visual encoder for the bandwidth-limited camera channel.

A transformer rather than a CNN on purpose: the cloud receives an arbitrary
*subset* of the image's patches, and a transformer consumes exactly the tokens
it was given plus their positional codes. A CNN would need the missing patches
zero-filled, which both invents edges and makes "dropped" indistinguishable from
"genuinely dark".

Two heads:

* ``ball_head``  -> the 6 object dimensions of the privileged state, in the
  teacher's normalised space. Feeding those into the frozen catching policy is
  the V1 path: visual state estimation, everything else untouched.
* ``action_head`` -> the 18-dim action directly from visual + proprioceptive
  features. That is the V2 path, the end-to-end visual policy.
"""
from __future__ import annotations

import torch
import torch.nn as nn

# layout of the 30-dim state produced by visual_common.raw_state
OBJECT_SLICE = slice(12, 18)                       # pos3d (3) + v_lin_3d (3)
PROPRIO_INDEX = list(range(0, 12)) + list(range(18, 30))   # 24 dims


def patchify(images: torch.Tensor, patch: int) -> torch.Tensor:
    """(B, H, W, 3) uint8/float -> (B, n_patches, patch*patch*3) float in [0, 1]."""
    if images.dtype == torch.uint8:
        images = images.float().div_(255.0)
    b, h, w, c = images.shape
    side = h // patch
    x = images.reshape(b, side, patch, side, patch, c)
    x = x.permute(0, 1, 3, 2, 4, 5).reshape(b, side * side, patch * patch * c)
    return x


class PatchTokenEncoder(nn.Module):
    def __init__(self, resolution=224, patch=16, dim=128, depth=4, heads=4,
                 mlp_ratio=2.0, dropout=0.0):
        super().__init__()
        self.resolution, self.patch = resolution, patch
        self.side = resolution // patch
        self.n_patches = self.side * self.side
        self.embed = nn.Linear(patch * patch * 3, dim)
        self.pos = nn.Parameter(torch.zeros(self.n_patches, dim))
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=int(dim * mlp_ratio),
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)

    def forward(self, tokens: torch.Tensor, index: torch.Tensor):
        """tokens (B, K, patch*patch*3), index (B, K) -> (cls (B, dim), per-token (B, K, dim))."""
        x = self.embed(tokens) + self.pos[index]
        x = torch.cat((self.cls.expand(x.shape[0], -1, -1), x), dim=1)
        x = self.norm(self.blocks(x))
        return x[:, 0], x[:, 1:]


class VisualPolicy(nn.Module):
    def __init__(self, resolution=224, patch=16, dim=128, depth=4, heads=4,
                 proprio_dim=24, action_dim=18, head_units=(256, 128)):
        super().__init__()
        self.encoder = PatchTokenEncoder(resolution, patch, dim, depth, heads)
        self.ball_head = nn.Sequential(
            nn.Linear(dim, dim), nn.ELU(), nn.Linear(dim, 6))

        layers, in_dim = [], dim + proprio_dim
        for out_dim in head_units:
            layers += [nn.Linear(in_dim, out_dim), nn.ELU()]
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, action_dim))
        self.action_head = nn.Sequential(*layers)

    @property
    def n_patches(self) -> int:
        return self.encoder.n_patches

    def forward(self, tokens, index, proprio=None):
        feature, _ = self.encoder(tokens, index)
        ball = self.ball_head(feature)
        action = self.action_head(torch.cat((feature, proprio), dim=-1)) \
            if proprio is not None else None
        return ball, action


def splice_object(normalized_state: torch.Tensor, ball: torch.Tensor) -> torch.Tensor:
    """Replace the 6 object dims of a normalised state with the visual estimate."""
    out = normalized_state.clone()
    out[:, OBJECT_SLICE] = ball
    return out


def sample_tokens(all_tokens: torch.Tensor, keep: int, generator=None):
    """Keep a random subset of patches, independently per sample.

    Used as training augmentation: a policy trained only on complete images has
    never seen holes, and the mask search that follows would then face a model
    whose output jumps for any removal -- the search degenerates into keeping
    everything. Training across the whole sparsity range avoids that.
    """
    b, n, _ = all_tokens.shape
    keep = max(1, min(int(keep), n))
    scores = torch.rand(b, n, device=all_tokens.device, generator=generator)
    index = scores.topk(keep, dim=1, largest=False).indices.sort(dim=1).values
    tokens = torch.gather(all_tokens, 1, index.unsqueeze(-1).expand(-1, -1, all_tokens.shape[-1]))
    return tokens, index


def gather_tokens(all_tokens: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    return torch.gather(all_tokens, 1,
                        index.unsqueeze(-1).expand(-1, -1, all_tokens.shape[-1]))


class BallHeatmapHead(nn.Module):
    """Locate the ball by scoring each received patch instead of regressing xyz.

    A pooled CLS feature has to carry precise spatial information through global
    averaging, which is exactly what pooling throws away: the first version of
    this model sat at ~10 px of localisation error on a ball only 2-6 px across.
    Scoring tokens and taking a soft-argmax keeps the geometry where it already
    lives -- in which token fired -- and the per-token offset recovers sub-patch
    precision. The score map is also, for free, the importance map the project
    needs for its interpretability claim.
    """

    def __init__(self, dim: int, patch: int, resolution: int):
        super().__init__()
        self.patch, self.resolution = patch, resolution
        self.side = resolution // patch
        self.score = nn.Linear(dim, 1)
        self.offset = nn.Linear(dim, 2)
        self.depth = nn.Linear(dim, 1)

    def forward(self, token_feat: torch.Tensor, index: torch.Tensor):
        logit = self.score(token_feat).squeeze(-1)               # (B, K)
        weight = torch.softmax(logit, dim=1)

        col = (index % self.side).to(token_feat.dtype)
        row = torch.div(index, self.side, rounding_mode="floor").to(token_feat.dtype)
        centre = torch.stack(((col + 0.5) * self.patch, (row + 0.5) * self.patch), -1)
        offset = 0.5 * self.patch * torch.tanh(self.offset(token_feat))
        uv = (weight.unsqueeze(-1) * (centre + offset)).sum(1)   # (B, 2) soft-argmax

        depth = (weight * nn.functional.softplus(self.depth(token_feat).squeeze(-1))).sum(1)
        return uv, depth, logit


class VisualPolicyHeatmap(nn.Module):
    """Heatmap localisation -> object state, with the same two output paths."""

    def __init__(self, resolution=224, patch=16, dim=128, depth=4, heads=4,
                 proprio_dim=24, action_dim=18, head_units=(256, 128)):
        super().__init__()
        self.encoder = PatchTokenEncoder(resolution, patch, dim, depth, heads)
        self.ball = BallHeatmapHead(dim, patch, resolution)
        self.visible = nn.Linear(dim, 1)
        # (u, v, depth, p_visible) -> the 6 object dims; this small map absorbs the
        # fixed camera-to-base transform instead of it being hard-coded
        self.to_state = nn.Sequential(
            nn.Linear(4 + dim, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(),
            nn.Linear(128, 6))

        layers, in_dim = [], dim + proprio_dim
        for out_dim in head_units:
            layers += [nn.Linear(in_dim, out_dim), nn.ELU()]
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, action_dim))
        self.action_head = nn.Sequential(*layers)

    @property
    def n_patches(self) -> int:
        return self.encoder.n_patches

    def forward(self, tokens, index, proprio=None):
        cls, token_feat = self.encoder(tokens, index)
        uv, depth, logit = self.ball(token_feat, index)
        vis_logit = self.visible(cls).squeeze(-1)

        res = self.ball.resolution
        feat = torch.cat((uv / res - 0.5, depth.unsqueeze(-1),
                          torch.sigmoid(vis_logit).unsqueeze(-1), cls), dim=-1)
        state = self.to_state(feat)
        action = self.action_head(torch.cat((cls, proprio), dim=-1)) \
            if proprio is not None else None
        return {"state": state, "uv": uv, "depth": depth,
                "patch_logit": logit, "vis_logit": vis_logit, "action": action}


class VisualPolicyRecurrent(nn.Module):
    """Heatmap localisation plus memory on the receiving side.

    A single frame fixes where the ball is but not how fast it is moving, and the
    measured failure is dominated by velocity error (0.75 m/s) rather than
    position error (0.13 m). The per-frame errors are also strongly correlated in
    time (lag-1 autocorrelation 0.61), which is exactly the structure a filter can
    remove. The recurrence lives on the cloud side, so it costs no bandwidth: the
    history is already there.
    """

    def __init__(self, resolution=224, patch=16, dim=128, depth=4, heads=4,
                 proprio_dim=24, action_dim=18, hidden=192, head_units=(256, 128)):
        super().__init__()
        self.encoder = PatchTokenEncoder(resolution, patch, dim, depth, heads)
        self.ball = BallHeatmapHead(dim, patch, resolution)
        self.visible = nn.Linear(dim, 1)
        self.hidden_size = hidden
        self.frame_dim = dim + 4
        self.gru = nn.GRU(self.frame_dim, hidden, batch_first=True)
        self.to_state = nn.Sequential(
            nn.Linear(hidden, 128), nn.ELU(), nn.Linear(128, 6))

        layers, in_dim = [], hidden + proprio_dim
        for out_dim in head_units:
            layers += [nn.Linear(in_dim, out_dim), nn.ELU()]
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, action_dim))
        self.action_head = nn.Sequential(*layers)

    @property
    def n_patches(self) -> int:
        return self.encoder.n_patches

    def frame_features(self, tokens, index):
        """Per-frame visual features; shared by the sequence and streaming paths."""
        cls, token_feat = self.encoder(tokens, index)
        uv, depth, logit = self.ball(token_feat, index)
        vis_logit = self.visible(cls).squeeze(-1)
        res = self.ball.resolution
        feat = torch.cat((cls, uv / res - 0.5, depth.unsqueeze(-1),
                          torch.sigmoid(vis_logit).unsqueeze(-1)), dim=-1)
        return feat, {"uv": uv, "depth": depth, "patch_logit": logit,
                      "vis_logit": vis_logit}

    def forward_sequence(self, tokens, index, proprio, lengths=None):
        """tokens (B, T, K, D), index (B, T, K) -> per-step outputs."""
        b, t = tokens.shape[:2]
        feat, aux = self.frame_features(
            tokens.reshape(b * t, *tokens.shape[2:]), index.reshape(b * t, -1))
        seq, _ = self.gru(feat.reshape(b, t, self.frame_dim))
        state = self.to_state(seq)
        action = self.action_head(torch.cat((seq, proprio), dim=-1)) \
            if proprio is not None else None
        aux = {k: v.reshape(b, t, *v.shape[1:]) for k, v in aux.items()}
        return {"state": state, "action": action, **aux}

    def forward_step(self, tokens, index, proprio=None, hidden=None):
        """One frame at a time, carrying the hidden state (deployment path)."""
        feat, aux = self.frame_features(tokens, index)
        out, hidden = self.gru(feat.unsqueeze(1), hidden)
        out = out[:, 0]
        state = self.to_state(out)
        action = self.action_head(torch.cat((out, proprio), dim=-1)) \
            if proprio is not None else None
        return {"state": state, "action": action, "hidden": hidden, **aux}
