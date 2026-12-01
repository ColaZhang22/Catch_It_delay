"""Figures for the visual-policy training run.

    python tools/plot_training.py --run outputs/vp_rec_100k

Produces, under the run directory:
    loss_curves.png     per-component losses and the train/val gap
    heatmap_<n>.png     the per-patch importance map on sample frames

The success-rate-over-training figure needs closed-loop evaluation of the
periodic snapshots; `tools/eval_snapshots.py` writes `snapshots.json`, and this
script draws it when that file exists.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
# fixed categorical order, never cycled
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


def style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, color=INK, fontsize=10, pad=10)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_facecolor(SURFACE)


def load(run):
    with open(os.path.join(run, "history.jsonl")) as f:
        return [json.loads(l) for l in f]


def plot_losses(run, rows):
    key = sorted(rows[-1]["val"], key=lambda s: -int(s[4:]))[0]
    ep = np.array([r["epoch"] for r in rows])
    val_ball = np.array([r["val"][key]["ball_mse"] for r in rows])
    val_act = np.array([r["val"][key]["action_mse"] for r in rows])
    tr_ball = np.array([r["train_ball_mse"] for r in rows])
    tr_act = np.array([r["train_action_mse"] for r in rows])
    has_parts = "train_uv" in rows[-1]

    n = 3 if has_parts else 2
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.2), facecolor=SURFACE)

    # The train curve sits ABOVE val, which looks like a bug and is not: training
    # draws a random budget K' ~ U{4,196} every step, while this val series is the
    # full image. The train curve is therefore an average over harder tasks. The
    # like-for-like comparison is the physical-unit one in trainval.json.
    ax = axes[0]
    ax.plot(ep, tr_ball, color=SERIES[0], lw=2, ls="--", label="train (random K)")
    ax.plot(ep, val_ball, color=SERIES[0], lw=2, label="val (K=196)")
    b = int(val_ball.argmin())
    ax.plot(ep[b], val_ball[b], "o", color=SERIES[0], ms=8,
            markeredgecolor=SURFACE, markeredgewidth=2, zorder=5)
    ax.annotate(f"best {val_ball[b]:.4f}\n@ epoch {ep[b]}",
                xy=(ep[b], val_ball[b]), xytext=(0.45, 0.75),
                textcoords="axes fraction", color=INK2, fontsize=8,
                arrowprops=dict(arrowstyle="-", color=GRID, lw=1.2))
    ax.set_yscale("log")
    style(ax, "epoch", "ball MSE", "Object-state loss")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    ax.annotate("train is above val because it averages over\n"
                "random budgets; val here is the full image",
                xy=(0.03, 0.03), xycoords="axes fraction", color=INK2,
                fontsize=7.5, va="bottom")

    ax = axes[1]
    ax.plot(ep, tr_act, color=SERIES[1], lw=2, ls="--", label="train")
    ax.plot(ep, val_act, color=SERIES[1], lw=2, label="val")
    ax.set_yscale("log")
    style(ax, "epoch", "action MSE", "Action-matching loss")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)

    if has_parts:
        ax = axes[2]
        for i, k in enumerate(("train_uv", "train_patch", "train_vis")):
            ax.plot(ep, [r[k] for r in rows], color=SERIES[i + 2], lw=2,
                    label=k.replace("train_", ""))
        ax.set_yscale("log")
        style(ax, "epoch", "loss", "Auxiliary terms (train)")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2)

    fig.suptitle(f"Training: {os.path.basename(run)}", color=INK, fontsize=12,
                 x=0.01, ha="left", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(run, "loss_curves.png")
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print("wrote", out)


def plot_success(run):
    """Closed-loop success against training progress, if snapshots were scored."""
    path = os.path.join(run, "snapshots.json")
    if not os.path.exists(path):
        print(f"skip success figure: {path} missing "
              f"(run tools/eval_snapshots.py first)")
        return
    with open(path) as f:
        data = json.load(f)
    budgets = sorted({r["keep"] for r in data}, reverse=True)
    fig, ax = plt.subplots(figsize=(6.2, 4.2), facecolor=SURFACE)
    for i, k in enumerate(budgets):
        rows = sorted([r for r in data if r["keep"] == k], key=lambda r: r["epoch"])
        ep = [r["epoch"] for r in rows]
        sr = [r["success_strict"] for r in rows]
        lo = [r["ci"][0] for r in rows]
        hi = [r["ci"][1] for r in rows]
        ax.fill_between(ep, lo, hi, color=SERIES[i], alpha=0.12, lw=0)
        ax.plot(ep, sr, color=SERIES[i], lw=2, marker="o", ms=5, label=f"K={k}")
    if data and "teacher" in data[0]:
        ax.axhline(data[0]["teacher"], color=INK2, lw=1.5, ls=":")
        ax.annotate("privileged teacher", xy=(0.02, data[0]["teacher"]),
                    xycoords=("axes fraction", "data"), va="bottom",
                    color=INK2, fontsize=8)
    style(ax, "epoch", "success_strict", "Closed-loop success over training")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    out = os.path.join(run, "success_curve.png")
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/vp_rec_100k")
    args = ap.parse_args()
    rows = load(args.run)
    print(f"{len(rows)} epochs in {args.run}")
    plot_losses(args.run, rows)
    plot_success(args.run)


if __name__ == "__main__":
    main()
