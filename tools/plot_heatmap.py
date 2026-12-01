"""Visualise what the policy looks at: the per-patch importance map.

The heatmap head scores every received token and takes a soft-argmax over those
scores, so the score distribution is not an attribution estimate bolted on after
the fact -- it is the quantity the localisation is computed from. Overlaying it
on the frame therefore shows the mechanism, not a proxy for it.

    python tools/plot_heatmap.py --policy outputs/vp_rec_100k/best.pth

Each panel draws the frame, the importance map, the predicted object position
and the ground-truth position, so agreement (or its absence) is visible rather
than asserted.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import visual_common as vc
from gym_dcmm.algs.ppo_dcmm.models_visual import (
    PROPRIO_INDEX, VisualPolicyHeatmap, VisualPolicyRecurrent, patchify,
    sample_tokens)

SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"

# One hue, light to dark: the 100->700 blue ramp. The lightest step means
# "near zero" and is allowed to recede toward the surface.
SEQ_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
            "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281",
            "#0d366b"]
def _overlay_cmap():
    """The ramp carries its own alpha: transparent where the probability is
    negligible, opaque at the peak. A uniformly translucent layer would instead
    wash the whole frame out, hiding the image it is supposed to annotate."""
    base = matplotlib.colors.LinearSegmentedColormap.from_list("seqblue", SEQ_BLUE)
    rgba = base(np.linspace(0, 1, 256))
    rgba[:, -1] = np.clip(np.linspace(0.0, 1.0, 256) ** 0.65, 0, 1) * 0.92
    return matplotlib.colors.ListedColormap(rgba)


CMAP = _overlay_cmap()

# dark-to-bright ramp for the glow style's colour bar: one warm hue
GLOW = matplotlib.colors.LinearSegmentedColormap.from_list(
    "glow", ["#0b0b0b", "#3a2408", "#7a4a0c", "#c07a12", "#eda100", "#ffd98a"])

# The softmax over patches is extremely peaked: in 81% of frames a single patch
# carries over 90% of the mass, and the runner-up sits near 1e-7. A linear scale
# therefore draws a binary mask, and even a log scale hides the tail unless the
# floor is set below that runner-up -- hence -9 rather than the -6 one would
# reach for by default.
LOG_FLOOR = -9.0


def build(policy_path, device):
    ckpt = torch.load(policy_path, map_location=device, weights_only=False)
    a = ckpt["args"]
    recurrent = "hidden" in a
    if recurrent:
        model = VisualPolicyRecurrent(
            resolution=224, patch=a["patch"], dim=a["dim"], depth=a["depth"],
            heads=a["heads"], hidden=a["hidden"]).to(device)
    else:
        model = VisualPolicyHeatmap(
            resolution=224, patch=a["patch"], dim=a["dim"], depth=a["depth"],
            heads=a["heads"]).to(device)
    weights = {k.replace("_orig_mod.", "", 1): v for k, v in ckpt["model"].items()}
    model.load_state_dict(weights)
    model.eval()
    return model, a, recurrent


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="outputs/vp_rec_100k/best.pth")
    ap.add_argument("--data", default="outputs/visual_data/val_100k")
    ap.add_argument("--keep", type=int, default=0, help="0 = full image")
    ap.add_argument("--episode", type=int, default=None)
    ap.add_argument("--panels", type=int, default=6)
    ap.add_argument("--style", choices=("overlay", "glow"), default="glow",
                    help="glow: dim the frame and light up what matters; "
                         "overlay: a translucent sequential ramp on the frame")
    ap.add_argument("--dim", type=float, default=0.16,
                    help="brightness kept where importance is negligible")
    ap.add_argument("--floor", type=float, default=LOG_FLOOR,
                    help="log10 probability mapped to black; below the "
                         "runner-up patch or the tail is clipped away")
    ap.add_argument("--scale", choices=("log", "linear"), default="log",
                    help="log reveals the tail; linear shows the raw weights")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    teacher, tn, hn = vc.build_teacher("assets/models/catch_two_stage.pth", device)
    model, targs, recurrent = build(args.policy, device)
    patch = targs["patch"]
    side = 224 // patch

    imgs = np.load(os.path.join(args.data, "images.npy"), mmap_mode="r")
    states = torch.from_numpy(np.load(os.path.join(args.data, "states.npy"))).to(device)
    uv_gt = np.load(os.path.join(args.data, "ball_uv.npy"))
    vis_gt = np.load(os.path.join(args.data, "ball_vis.npy"))
    ep = np.load(os.path.join(args.data, "ep_id.npy"))

    # one episode, evenly spaced frames, so the panels read as a trajectory
    chosen = args.episode if args.episode is not None else int(np.unique(ep)[1])
    idx_all = np.flatnonzero((ep == chosen) & vis_gt)
    if len(idx_all) < args.panels:
        idx_all = np.flatnonzero(ep == chosen)
    idx = idx_all[np.linspace(0, len(idx_all) - 1, args.panels).astype(int)]

    norm = vc.normalize(states, tn, hn)
    keep = model.n_patches if args.keep <= 0 else min(args.keep, model.n_patches)

    frames = torch.from_numpy(np.asarray(imgs[idx])).to(device)
    tokens_all = patchify(frames, patch)
    tokens, index = sample_tokens(tokens_all, keep)
    proprio = norm[idx][:, PROPRIO_INDEX]

    if recurrent:
        # score frames independently here: the panels are samples along an
        # episode, not a contiguous run, so a carried hidden state would be wrong
        feat, aux = model.frame_features(tokens, index)
        out = {"uv": aux["uv"], "patch_logit": aux["patch_logit"]}
    else:
        out = model(tokens, index, proprio)

    logit = out["patch_logit"].float().cpu().numpy()
    weight = np.exp(logit - logit.max(1, keepdims=True))
    weight /= weight.sum(1, keepdims=True)
    uv_pred = out["uv"].float().cpu().numpy()
    index_np = index.cpu().numpy()

    cols = min(3, args.panels)
    rows_n = int(np.ceil(args.panels / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.2 * cols, 4.7 * rows_n),
                             facecolor=SURFACE)
    axes = np.atleast_1d(axes).ravel()
    mesh = None

    for p in range(args.panels):
        ax = axes[p]
        if args.style != "glow":
            ax.imshow(np.asarray(imgs[idx[p]]))
        dense = np.zeros(side * side)
        dense[index_np[p]] = weight[p]

        if args.style == "glow":
            # importance drives the brightness of the frame itself: everything
            # recedes except what the model is using. Log-scaled, because the
            # softmax is peaked enough that a linear gain would light exactly
            # one patch and leave no gradation at all.
            g = np.log10(np.maximum(dense, 10.0 ** args.floor))
            g = np.clip((g - args.floor) / (0.0 - args.floor), 0, 1)
            # nearest-neighbour upsample; a patch is a patch, not a smooth blob
            gpix = np.kron(g.reshape(side, side), np.ones((patch, patch)))
            frame = np.asarray(imgs[idx[p]]).astype(np.float32) / 255.0
            lit = frame * (args.dim + (1.0 - args.dim) * gpix)[..., None]
            # a single warm hue on top, so the peak reads as "hot" rather than
            # merely "less dark"
            lit += (gpix ** 2.2)[..., None] * np.array([0.98, 0.70, 0.22]) * 0.45
            ax.imshow(np.clip(lit, 0, 1))
            mesh = mesh or matplotlib.cm.ScalarMappable(
                norm=matplotlib.colors.Normalize(args.floor, 0.0), cmap=GLOW)
            ax.set_xlim(0, 224); ax.set_ylim(224, 0)
            if vis_gt[idx[p]]:
                err = np.hypot(*(uv_pred[p] - uv_gt[idx[p]]))
                ax.set_title(f"frame {idx[p]}   error {err:.1f} px",
                             color=INK, fontsize=9, pad=6)
            else:
                ax.set_title(f"frame {idx[p]}   object out of view",
                             color=INK2, fontsize=9, pad=6)
            ax.set_xticks([]); ax.set_yticks([])
            continue

        if args.scale == "log":
            field = np.log10(np.maximum(dense, 10.0 ** args.floor))
            vmin, vmax = args.floor, 0.0
        else:
            field, vmin, vmax = dense, 0.0, 1.0
        # nearest, never interpolated: the real resolution is one 16x16 patch,
        # and smoothing would imply precision the map does not have
        mesh = ax.imshow(field.reshape(side, side), cmap=CMAP,
                         vmin=vmin, vmax=vmax, extent=(0, 224, 224, 0),
                         interpolation="nearest")
        # markers sit on a blue field, so they take contrasting non-blue ink
        ax.plot(*uv_pred[p], "o", ms=12, markerfacecolor="none",
                markeredgecolor="#eb6834", markeredgewidth=2.4, label="predicted")
        if vis_gt[idx[p]]:
            ax.plot(*uv_gt[idx[p]], "+", ms=14, color="#1baf7a",
                    markeredgewidth=2.4, label="ground truth")
            err = np.hypot(*(uv_pred[p] - uv_gt[idx[p]]))
            ax.set_title(f"frame {idx[p]}   error {err:.1f} px",
                         color=INK, fontsize=9, pad=6)
        else:
            ax.set_title(f"frame {idx[p]}   object out of view",
                         color=INK2, fontsize=9, pad=6)
        ax.set_xticks([]); ax.set_yticks([])
        if p == 0:
            ax.legend(frameon=False, fontsize=8, loc="lower left",
                      labelcolor=INK)

    for p in range(args.panels, len(axes)):
        axes[p].axis("off")

    label = ("log$_{10}$ patch probability" if args.scale == "log"
             or args.style == "glow" else "patch probability")
    fig.suptitle(f"Per-patch importance   ·   episode {chosen}   ·   K={keep}",
                 color=INK, fontsize=12, x=0.01, ha="left", y=0.995)
    # imshow forces equal aspect, so tight_layout leaves the rows touching and
    # the lower titles land on the panel above; set the gap explicitly
    fig.tight_layout(rect=[0, 0.10, 1, 0.95])
    fig.subplots_adjust(hspace=0.16)
    cax = fig.add_axes([0.28, 0.055, 0.44, 0.015])
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    cb.set_label(label, color=INK2, fontsize=9)
    cb.ax.tick_params(colors=INK2, labelsize=8)
    cb.outline.set_visible(False)
    out = args.out or os.path.join(os.path.dirname(args.policy),
                                   f"heatmap_ep{chosen}_K{keep}.png")
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print("wrote", out)


if __name__ == "__main__":
    main()
