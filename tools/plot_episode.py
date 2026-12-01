"""Every frame of one episode, not six chosen ones.

A six-panel figure samples the episode and so cannot show whether the estimate
is ever wrong; this draws the whole run as a contact sheet, each frame bordered
by whether the argmax patch was the object's own, with the per-frame error
underneath. Failures are then visible rather than absent by construction.

    python tools/plot_episode.py --episode 3

Also prints the hit rate over the whole validation split, so the single episode
drawn can be placed against the population rather than read as typical.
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
    OBJECT_SLICE, PROPRIO_INDEX, VisualPolicyRecurrent, patchify, sample_tokens)

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
HIT, MISS, BLIND = "#1baf7a", "#eb6834", "#9a9893"
LOG_FLOOR, DIM = -9.0, 0.10


def style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10, pad=8, loc="left")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_facecolor(SURFACE)
    ax.tick_params(labelsize=8, colors=INK2)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="outputs/vp_rec_100k/best.pth")
    p.add_argument("--data", default="outputs/visual_data/val_100k")
    p.add_argument("--episode", type=int, default=None)
    p.add_argument("--keep", type=int, default=0, help="0 = full image")
    p.add_argument("--cols", type=int, default=10)
    p.add_argument("--panel", type=float, default=1.45,
                   help="panel width in inches; the scene is only legible from "
                        "about 2.4 up")
    p.add_argument("--style", choices=("glow", "mark"), default="glow",
                   help="glow dims everything but the hot patch, which hides the "
                        "scene; mark keeps the frame at full brightness and tints "
                        "the hot patches instead")
    p.add_argument("--dim", type=float, default=DIM)
    p.add_argument("--source", choices=("prob", "logit"), default="prob",
                   help="prob: softmax, which exponentiates the score gap and so "
                        "renders near-binary; logit: the raw score, which keeps "
                        "the gradation the softmax destroys")
    p.add_argument("--floor", type=float, default=LOG_FLOOR,
                   help="prob only: the log10 probability mapped to no heat. The "
                        "softmax is peaked enough that a floor above the runner-up "
                        "(median 2.4e-07) clips the tail to nothing")
    p.add_argument("--span", choices=("episode", "frame"), default="episode",
                   help="logit only: normalise over the whole episode so the "
                        "panels stay comparable, or per frame so each one uses "
                        "its full range (and never looks uncertain)")
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    teacher, tn, hn = vc.build_teacher("assets/models/catch_two_stage.pth", device)
    ck = torch.load(args.policy, map_location=device, weights_only=False)
    a = ck["args"]
    model = VisualPolicyRecurrent(
        resolution=224, patch=a["patch"], dim=a["dim"], depth=a["depth"],
        heads=a["heads"], hidden=a["hidden"]).to(device)
    model.load_state_dict(
        {k.replace("_orig_mod.", "", 1): v for k, v in ck["model"].items()})
    model.eval()
    patch, res = a["patch"], 224
    side = res // patch

    imgs = np.load(os.path.join(args.data, "images.npy"), mmap_mode="r")
    states = torch.from_numpy(np.load(os.path.join(args.data, "states.npy"))).to(device)
    uv_gt = np.load(os.path.join(args.data, "ball_uv.npy"))
    vis_gt = np.load(os.path.join(args.data, "ball_vis.npy")).astype(bool)
    ep = np.load(os.path.join(args.data, "ep_id.npy"))
    norm = vc.normalize(states, tn, hn)
    pstd = tn.running_var.sqrt()[12:15]
    truth_patch = np.clip((uv_gt[:, 1] / patch).astype(int), 0, side - 1) * side \
        + np.clip((uv_gt[:, 0] / patch).astype(int), 0, side - 1)
    keep = model.n_patches if args.keep <= 0 else min(args.keep, model.n_patches)

    def run(idx):
        """One contiguous episode, so the GRU runs the way it does in deployment."""
        frames = torch.from_numpy(np.asarray(imgs[idx])).to(device)
        tokens, index = sample_tokens(patchify(frames, patch), keep)
        out = model.forward_sequence(
            tokens.unsqueeze(0), index.unsqueeze(0),
            norm[idx][:, PROPRIO_INDEX].unsqueeze(0))
        logit = out["patch_logit"][0].float()
        w = torch.softmax(logit, dim=1)
        top = index[torch.arange(len(idx), device=device), w.argmax(1)]
        perr = ((out["state"][0][:, :3] - norm[idx][:, 12:15]) * pstd).norm(dim=-1)
        return (w.cpu().numpy(), index.cpu().numpy(), out["uv"][0].cpu().numpy(),
                top.cpu().numpy(), perr.cpu().numpy(), logit.cpu().numpy())

    # the population the drawn episode belongs to
    all_hit = all_n = 0
    for e in np.unique(ep):
        i = np.flatnonzero(ep == e)
        _, _, _, top, _, _ = run(i)
        v = vis_gt[i]
        all_hit += int((top[v] == truth_patch[i][v]).sum())
        all_n += int(v.sum())
    print(f"整个验证集: argmax 命中真值块 {all_hit}/{all_n} = {all_hit/max(all_n,1):.3%}")

    chosen = args.episode if args.episode is not None else int(np.unique(ep)[1])
    idx = np.flatnonzero(ep == chosen)
    w, index_np, uv_pred, top, perr, logit = run(idx)
    if args.span == "episode":
        lo, hi = np.percentile(logit, 0.5), np.percentile(logit, 99.9)
    print(f"logit 范围: min {logit.min():.1f}  max {logit.max():.1f}  "
          f"每帧内极差中位数 {np.median(logit.max(1)-logit.min(1)):.1f}")
    v = vis_gt[idx]
    hit = (top == truth_patch[idx]) & v
    uv_err = np.hypot(*(uv_pred - uv_gt[idx]).T)
    print(f"幕 {chosen}: {len(idx)} 帧, 可见 {v.sum()}, "
          f"argmax 命中 {hit.sum()}/{v.sum()} = {hit.sum()/max(v.sum(),1):.1%}")

    n = len(idx)
    cols = args.cols
    rows = int(np.ceil(n / cols))
    w_in = args.panel
    # how concentrated the softmax is, in units of patches rather than nats:
    # k90 is the number that carries 90% of the mass, which is directly the
    # bandwidth question, and exp(H) its smooth counterpart
    ws = np.sort(w, axis=1)[:, ::-1]
    cum = np.cumsum(ws, axis=1)
    k90 = (cum < 0.90).sum(1) + 1
    k99 = (cum < 0.99).sum(1) + 1
    # normalise by log(K), not log(196): the softmax lives on the patches that
    # arrived, so its maximum entropy is set by the budget, not the grid
    H = -(w * np.log(np.maximum(w, 1e-12))).sum(1)
    Hn = H / np.log(w.shape[1])
    effn = np.exp(H)
    print(f"  集中度: k90 中位数 可见 {np.median(k90[v]):.0f} / 不可见 "
          f"{np.median(k90[~v]) if (~v).any() else float('nan'):.0f}   "
          f"有效块数 exp(H) 可见 {np.median(effn[v]):.1f} / "
          f"{np.median(effn[~v]) if (~v).any() else float('nan'):.1f}")

    fig = plt.figure(figsize=(w_in * cols, (w_in + 0.1) * rows + 8.0),
                     facecolor=SURFACE)
    gs = fig.add_gridspec(rows + 4, cols,
                          height_ratios=[1] * rows + [1.5, 1.5, 1.7, 1.7],
                          hspace=0.45, wspace=0.08)

    for k in range(n):
        ax = fig.add_subplot(gs[k // cols, k % cols])
        if args.source == "logit":
            if args.span == "frame":
                lo_, hi_ = logit[k].min(), logit[k].max()
            else:
                lo_, hi_ = lo, hi
            # patches that were never transmitted have no score at all; they sit
            # at the floor rather than being invented
            dense = np.full(side * side, lo_, dtype=np.float64)
            dense[index_np[k]] = logit[k]
            g = np.clip((dense - lo_) / max(hi_ - lo_, 1e-9), 0, 1)
        else:
            dense = np.zeros(side * side)
            dense[index_np[k]] = w[k]
            g = np.log10(np.maximum(dense, 10.0 ** args.floor))
            g = np.clip((g - args.floor) / (0.0 - args.floor), 0, 1)
        gpix = np.kron(g.reshape(side, side), np.ones((patch, patch)))
        frame = np.asarray(imgs[idx[k]]).astype(np.float32) / 255.0
        if args.style == "glow":
            lit = frame * (args.dim + (1.0 - args.dim) * gpix)[..., None]
            lit += (gpix ** 2.2)[..., None] * np.array([0.98, 0.70, 0.22]) * 0.45
        else:
            # the frame keeps its own brightness and the heat is laid over it,
            # so the scene stays readable while the hot patches still stand out
            a_ = (gpix ** 0.7)[..., None] * 0.70
            lit = frame * (1 - a_) + a_ * np.array([1.0, 0.72, 0.18])
        # nearest, never interpolated: the map's real resolution is one 16x16
        # patch, and matplotlib's default antialiasing when the 224 px frame is
        # fitted into a smaller panel blurs that into a false smoothness
        ax.imshow(np.clip(lit, 0, 1), interpolation="nearest")
        # outline the argmax patch: at this size a tinted 16 px block is easy to
        # miss against a bright scene
        r_, c_ = divmod(int(top[k]), side)
        # with the object out of frame there is no right patch, so the argmax is
        # neither a hit nor a miss and must not be drawn as one
        box = HIT if hit[k] else (BLIND if not v[k] else MISS)
        ax.add_patch(plt.Rectangle((c_ * patch - 0.5, r_ * patch - 0.5), patch,
                                   patch, fill=False, edgecolor=box, lw=1.6))
        if v[k]:
            ms = 7 if args.panel < 2.0 else 13
            ax.plot(*uv_gt[idx[k]], "+", ms=ms, color="#2a78d6",
                    markeredgewidth=1.8)
        c = HIT if hit[k] else (BLIND if not v[k] else MISS)
        for s in ax.spines.values():
            s.set_color(c)
            s.set_linewidth(2.0)
        fs = 6.5 if args.panel < 2.0 else 9
        ax.set_title(f"{k}   {uv_err[k]:.1f} px" if v[k] else f"{k}   out of view",
                     fontsize=fs, color=INK2, pad=3)
        ax.set_xticks([]); ax.set_yticks([])

    t = np.arange(n)
    ax = fig.add_subplot(gs[rows, :])
    ax.plot(t, np.where(v, uv_err, np.nan), color="#2a78d6", lw=2)
    for k in np.flatnonzero(~v):
        ax.axvspan(k - 0.5, k + 0.5, color=GRID, lw=0)
    for k in np.flatnonzero(v & ~hit):
        ax.axvspan(k - 0.5, k + 0.5, color=MISS, alpha=0.22, lw=0)
    style(ax, "", "uv error (px)", "Pixel error  ·  grey = object out of view, "
                                   "orange = argmax on the wrong patch")
    ax.set_xlim(-0.5, n - 0.5)

    ax = fig.add_subplot(gs[rows + 1, :])
    ax.plot(t, perr, color="#eb6834", lw=2)
    for k in np.flatnonzero(~v):
        ax.axvspan(k - 0.5, k + 0.5, color=GRID, lw=0)
    style(ax, "", "position error (m)", "3D position error")
    ax.set_xlim(-0.5, n - 0.5)

    ax = fig.add_subplot(gs[rows + 2, :])
    for k in np.flatnonzero(~v):
        ax.axvspan(k - 0.5, k + 0.5, color=GRID, lw=0)
    ax.plot(t, Hn, color="#2a78d6", lw=2.2)
    ax.fill_between(t, 0, Hn, color="#2a78d6", alpha=0.12, lw=0)
    ax.set_ylim(0, max(0.35, Hn.max() * 1.15))
    style(ax, "", "H / log K", "Softmax entropy  ·  0 = one patch, 1 = uniform "
                               f"over all {w.shape[1]}")
    ax.set_xlim(-0.5, n - 0.5)

    ax = fig.add_subplot(gs[rows + 3, :])
    for k in np.flatnonzero(~v):
        ax.axvspan(k - 0.5, k + 0.5, color=GRID, lw=0)
    ax.plot(t, k90, color="#1baf7a", lw=2.2, label="k90  (patches for 90% mass)")
    ax.plot(t, k99, color="#1baf7a", lw=1.6, ls="--", alpha=0.7, label="k99")
    ax.plot(t, effn, color="#eda100", lw=2, label="exp(entropy)  effective patches")
    ax.axhline(1, color=INK2, lw=1, ls=":")
    ax.axhline(model.n_patches, color=INK2, lw=1, ls=":")
    ax.annotate("one patch", xy=(0.004, 1), xycoords=("axes fraction", "data"),
                va="bottom", color=INK2, fontsize=7.5)
    ax.annotate(f"all {model.n_patches}", xy=(0.004, model.n_patches),
                xycoords=("axes fraction", "data"), va="top", color=INK2,
                fontsize=7.5)
    ax.set_yscale("log")
    ax.set_ylim(0.8, model.n_patches * 1.6)
    style(ax, "frame", "patches", "Softmax concentration  ·  how many patches "
                                  "the mass actually sits on")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, ncol=3, loc="upper left")
    ax.set_xlim(-0.5, n - 0.5)

    fig.suptitle(f"Episode {chosen}  ·  every frame  ·  K={keep}  ·  "
                 f"argmax hit {hit.sum()}/{v.sum()}",
                 color=INK, fontsize=12, x=0.01, ha="left", y=0.996)
    out = args.out or os.path.join(os.path.dirname(args.policy),
                                   f"episode{chosen}_all.png")
    fig.savefig(out, dpi=130, facecolor=SURFACE, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
