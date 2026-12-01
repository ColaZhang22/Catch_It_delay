"""Figures for the closed-loop pipeline: success vs bytes, and the softmax /
entropy account of *why* a variable patch budget keeps the success rate.

    python tools/plot_pipeline.py --dir outputs/pipeline_eval

Reads outputs of eval_pipeline.py:
    configs/<name>.json        success, paired outcomes, mean K, bytes
    configs/<name>_steps.npz   one row per robot per control step
    episode<seed>_<cfg>.npz    every frame of one episode (optional)

Figures (PNG, written next to the inputs):
    sr_vs_bytes.png      success (Wilson 95%) vs uplink image bytes / frame
    entropy_budget.png   selector entropy -> patches sent, pixels covered,
                         measurement error; fixed vs adaptive budgets
    timeline.png         the same quantities against time since release
    sr_vs_delay.png      success vs uplink delay (EKF prediction / stale EKF /
                         stale truth), and the teacher's position error over time
    episode_glow.png     one episode, every frame: selector softmax as glow,
                         sent patches outlined, entropy and K underneath
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"          # categorical slots 1-3
REF = "#9a9893"
PATCH_BYTES = 16 * 16 * 3 + 16 * 16 * 2 + 1


def style(ax, xlabel="", ylabel="", title=""):
    ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    if title:
        ax.set_title(title, color=INK, fontsize=10, pad=8, loc="left")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.set_facecolor(SURFACE)
    ax.tick_params(labelsize=8, colors=INK2)


def load(d):
    res = {}
    for f in glob.glob(os.path.join(d, "configs", "*.json")):
        r = json.load(open(f))
        npz = f.replace(".json", "_steps.npz")
        r["steps"] = dict(np.load(npz)) if os.path.exists(npz) else None
        res[r["name"]] = r
    return res


def sr_vs_bytes(res, out):
    """Left: the whole bandwidth range (log). Right: the 1-3 KB knee, linear,
    where the adaptive and small fixed budgets sit on top of each other."""
    fig, (ax, az) = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=SURFACE,
                                 gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.22})
    t = res["truth"]["success_strict"]
    style(ax, "uplink image bytes / frame (log)", "success rate (strict)",
          "(a) Success vs bandwidth  ·  300 paired test episodes, Wilson 95%")
    style(az, "uplink image bytes / frame", "",
          "(b) Zoom on the knee: fixed vs adaptive budget")

    def pt(name):
        r = res[name]
        y = r["success_strict"]
        return r["bytes_image"], y, [[max(y - r["ci"][0], 0)], [max(r["ci"][1] - y, 0)]]

    fixed = sorted([n for n in res if n.startswith("top") and "noprior" not in n],
                   key=lambda n: int(n[3:]))
    adapt = sorted([n for n in res if n.startswith("tau") and "noprior" not in n],
                   key=lambda n: float(n[3:]))
    for a in (ax, az):
        a.axhline(t, color=INK2, lw=1.2)
        a.axhspan(t - 0.05, t, color=GRID, alpha=0.6, lw=0)
        for names, col, mk, lab in ((fixed, S1, "o", "selector, fixed K (top-k), with prior"),
                                    (adapt, S2, "s", "selector, adaptive K (mass τ), with prior")):
            xs = [res[n]["bytes_image"] for n in names]
            ys = [res[n]["success_strict"] for n in names]
            a.plot(xs, ys, color=col, lw=2, zorder=2)
            for i, n in enumerate(names):
                x, y, e = pt(n)
                a.errorbar([x], [y], yerr=e, color=col, marker=mk, ms=7, capsize=3,
                           mec=SURFACE, mew=1.5, lw=0, elinewidth=1.5,
                           label=lab if i == 0 else None, zorder=3)
        for name, label, mk, col, hollow in (
                ("oracle", "oracle patches", "D", S3, False),
                ("full", "full image (196 patches)", "^", REF, False),
                ("rand16", "16 random patches", "v", REF, True),
                ("tau0.95_noprior", "adaptive τ=0.95, no prior (main config)", "P", S2, False)):
            if name not in res:
                continue
            x, y, e = pt(name)
            a.errorbar([x], [y], yerr=e, color=col, marker=mk, ms=7, capsize=3, lw=0,
                       elinewidth=1.5, mfc=SURFACE if hollow else col, mec=col,
                       label=label, zorder=3)
    ax.annotate(f"privileged teacher {t:.3f}  (shaded: within 5 pp)", (0.99, t),
                xycoords=("axes fraction", "data"), ha="right", va="bottom",
                fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    for n in fixed:
        x, y, _ = pt(n)
        ax.annotate(f"K={n[3:]}", (x, y), xytext=(6, -14), textcoords="offset points",
                    fontsize=7.5, color=INK2)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="center right")
    # zoom
    az.set_xlim(1000, 3000)
    az.set_ylim(0.62, 0.92)
    offsets = {"tau0.8": (8, 6), "tau0.9": (-46, -30), "tau0.95": (8, 6), "tau0.99": (34, -40)}
    for i, n in enumerate(adapt):
        x, y, _ = pt(n)
        lead = {"arrowstyle": "-", "color": INK2, "lw": 0.6} if n == "tau0.99" else None
        az.annotate(f"τ={n[3:]}\nK̄={res[n]['K_mean']:.2f}", (x, y),
                    xytext=offsets.get(n, (8, 6)), arrowprops=lead,
                    textcoords="offset points", fontsize=7.5, color=INK2)
    if "tau0.95_noprior" in res:
        x, y, _ = pt("tau0.95_noprior")
        az.annotate(f"τ=0.95, no prior (main)\nK̄={res['tau0.95_noprior']['K_mean']:.2f}",
                    (x, y), xytext=(1880, 0.872), textcoords="data", fontsize=7.5,
                    color=INK2, arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
    for n in fixed:
        x, y, _ = pt(n)
        if x <= 3000:
            az.annotate(f"K={n[3:]}", (x, y), xytext=(8, -16), textcoords="offset points",
                        fontsize=7.5, color=INK2)
    if "oracle" in res:
        x, y, _ = pt("oracle")
        az.annotate(f"oracle\nK̄={res['oracle']['K_mean']:.2f}", (x, y), xytext=(8, 8),
                    textcoords="offset points", fontsize=7.5, color=INK2)
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def binned(x, y, edges, stat=np.mean):
    idx = np.digitize(x, edges) - 1
    m = np.full(len(edges) - 1, np.nan)
    n = np.zeros(len(edges) - 1, int)
    for b in range(len(edges) - 1):
        s = (idx == b) & np.isfinite(y)
        n[b] = s.sum()
        if n[b] >= 30:
            m[b] = stat(y[s])
    return m, n


def entropy_budget(res, out, adaptive="tau0.95_noprior", fixed=("top1", "top2")):
    cfgs = [(adaptive, S2, "adaptive τ=0.95, no prior")] + \
        [(f, c, f"fixed K={f[3:]}") for f, c in zip(fixed, (S1, S3))]
    cfgs = [c for c in cfgs if c[0] in res and res[c[0]]["steps"] is not None]
    if not cfgs:
        return
    edges = np.linspace(0, 2.4, 13)
    mid = 0.5 * (edges[1:] + edges[:-1])
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.8), facecolor=SURFACE,
                            gridspec_kw={"wspace": 0.32})
    a = res[adaptive]["steps"]
    vis = (a["visible"] > 0.5) & (a["n_pix"] >= 2) & np.isfinite(a["H_sel"])
    axs[0].bar(mid, np.histogram(a["H_sel"][vis], edges)[0] / vis.sum(),
               width=(edges[1] - edges[0]) - 0.02, color=S2, alpha=0.85)
    style(axs[0], "selector entropy H (nats)", "share of visible frames",
          "(a) How uncertain the edge is")
    for name, col, label in cfgs:
        s = res[name]["steps"]
        v = (s["visible"] > 0.5) & (s["n_pix"] >= 2) & np.isfinite(s["H_sel"])
        h = s["H_sel"][v]
        k, _ = binned(h, s["K"][v], edges)
        c, _ = binned(h, s["cover"][v], edges)
        ok = v & (s["found_p"] > 0.5)
        e, _ = binned(s["H_sel"][ok], s["e_3d"][ok] * 1000, edges, np.median)
        axs[1].plot(mid, k, color=col, lw=2, marker="o", ms=4, label=label)
        axs[2].plot(mid, c, color=col, lw=2, marker="o", ms=4, label=label)
        axs[3].plot(mid, e, color=col, lw=2, marker="o", ms=4, label=label)
    axs[1].plot(mid, np.exp(mid), color=INK2, lw=1, ls=":",
                label="exp(H) = effective #patches")
    style(axs[1], "selector entropy H (nats)", "patches sent K",
          "(b) Budget follows entropy")
    style(axs[2], "selector entropy H (nats)", "object pixels covered",
          "(c) Coverage")
    style(axs[3], "selector entropy H (nats)", "per-frame 3D error, median (mm)",
          "(d) Cloud measurement error")
    hist = np.histogram(a["H_sel"][vis], edges)[0] / max(vis.sum(), 1)
    hi = edges[1:][hist > 0.005].max() if (hist > 0.005).any() else edges[-1]
    for ax in axs:
        ax.set_xlim(-0.05, hi + 0.05)
    axs[2].set_ylim(0.5, 1.01)
    if any(np.isfinite(l.get_ydata()).any() for l in axs[3].get_lines()):
        axs[3].set_yscale("log")
    axs[1].set_ylim(0.5, 5.5)
    axs[1].legend(frameon=False, fontsize=8, labelcolor=INK2)
    axs[2].legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def rel_time(s):
    """Control steps relative to each episode's release (held frames < 0)."""
    t = np.full(len(s["step"]), np.nan)
    for seed in np.unique(s["seed"]):
        m = s["seed"] == seed
        rel = m & (s["since"] == 0)
        if rel.any():
            r0 = s["step"][rel][0]
            t[m] = s["step"][m] - r0
    return t


def timeline(res, out, names=(("tau0.95_noprior", S2, "adaptive τ=0.95, no prior"),
                              ("top1", S1, "fixed K=1"))):
    names = [n for n in names if n[0] in res and res[n[0]]["steps"] is not None]
    if not names:
        return
    t = np.arange(-8, 26)
    rows = [("H_sel", "edge H (nats)"), ("K", "patches K"),
            ("H_meas", "cloud H (nats)"), ("e_3d", "meas. error (mm)"),
            ("e_vel", "EKF |Δv| (m/s)")]
    fig, axs = plt.subplots(len(rows), 1, figsize=(8, 11), sharex=True, facecolor=SURFACE,
                            gridspec_kw={"hspace": 0.28})
    for (key, label), ax in zip(rows, axs):
        for name, col, lab in names:
            s = res[name]["steps"]
            sc = rel_time(s)
            y = []
            for tt in t:
                m = sc == tt
                v = s[key][m]
                if key == "e_3d":
                    v = v[(s["found_p"][m] > 0.5)] * 1000
                y.append(np.nanmean(v) if np.isfinite(v).sum() >= 20 else np.nan)
            ax.plot(t, y, color=col, lw=2, label=lab)
        ax.axvline(0, color=INK2, lw=1, ls=":")
        style(ax, "", label)
        if key == "e_3d" and any(np.nanmax(l.get_ydata(), initial=0) > 0
                                 for l in ax.get_lines()[:-1]):
            ax.set_yscale("log")
    axs[0].set_title("Over an episode  ·  mean over 300 episodes, 0 = release",
                     color=INK, fontsize=10, pad=8, loc="left")
    axs[0].legend(frameon=False, fontsize=8, labelcolor=INK2)
    axs[-1].set_xlabel("control steps since release (40 ms)", fontsize=9, color=INK2)
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


DELAYS = (0, 1, 2, 3)                     # control steps of 40 ms


def sr_vs_delay(res, out, base="tau0.95_noprior"):
    """(a) success vs uplink delay: EKF prediction over the delay, the stale EKF
    estimate, and the stale true state. (b) where the delay error lives: the
    object position the teacher receives, against time since release."""
    series = [
        ([f"{base}_d{d}" for d in DELAYS], S2, "s",
         "pipeline, EKF predicts over the delay"),
        ([f"{base}_d0"] + [f"{base}_d{d}_nocomp" for d in DELAYS[1:]], S1, "o",
         "pipeline, stale EKF estimate (no prediction)"),
        (["truth"] + [f"truth_d{d}" for d in DELAYS[1:]], S3, "D",
         "true state, stale (no prediction)"),
    ]
    if not all(n in res for n in series[0][0]):
        return
    fig, (ax, az) = plt.subplots(1, 2, figsize=(13, 4.6), facecolor=SURFACE,
                                 gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.22})
    style(ax, "uplink delay (ms)", "success rate (strict)",
          "(a) Success vs uplink delay  ·  300 paired test episodes, Wilson 95%")
    t0 = res["truth"]["success_strict"]
    ax.axhline(t0, color=INK2, lw=1.2, label=f"teacher, true state, no delay ({t0:.3f})")
    for j, (names, col, mk, lab) in enumerate(series):
        pts = [(40 * d + 2.5 * (j - 1), res[n]) for d, n in zip(DELAYS, names) if n in res]
        xs = [p[0] for p in pts]
        ys = [p[1]["success_strict"] for p in pts]
        lo = [max(y - p[1]["ci"][0], 0) for y, p in zip(ys, pts)]
        hi = [max(p[1]["ci"][1] - y, 0) for y, p in zip(ys, pts)]
        ax.errorbar(xs, ys, yerr=[lo, hi], color=col, marker=mk, ms=7, capsize=3, lw=2,
                    elinewidth=1.5, mec=SURFACE, mew=1.5, label=lab, zorder=3)
        ax.annotate(f"{ys[-1]:.2f}", (xs[-1], ys[-1]), xytext=(8, -3),
                    textcoords="offset points", fontsize=8, color=INK2)
    ax.set_xticks([40 * d for d in DELAYS])
    ax.set_xlim(-12, 140)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper center",
              bbox_to_anchor=(0.5, -0.14), ncol=2)

    style(az, "control steps since release (40 ms)", "teacher's object position error (cm, log)",
          "(b) Where the delay error lives  ·  mean over episodes")
    ramp = ("#f7c4a8", "#f1955f", "#d9561f", "#8f3510")   # S2 hue, light -> dark
    t = np.arange(-6, 24)
    curves = [(f"{base}_d{d}", ramp[d], "-", f"predicted, {40 * d} ms") for d in DELAYS] + \
             [(f"{base}_d3_nocomp", S1, "--", "stale estimate, 120 ms")]
    for name, col, ls, lab in curves:
        if name not in res or res[name]["steps"] is None:
            continue
        s = res[name]["steps"]
        sc = rel_time(s)
        y = []
        for tt in t:
            v = s["e_pos"][sc == tt] * 100
            y.append(np.mean(v) if np.isfinite(v).sum() >= 20 else np.nan)
        az.plot(t, y, color=col, lw=2, ls=ls, label=lab)
    az.axvline(0, color=INK2, lw=1, ls=":")
    az.annotate("release", (0, 1), xycoords=("data", "axes fraction"), xytext=(4, -12),
                textcoords="offset points", fontsize=8, color=INK2)
    az.set_yscale("log")
    az.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper center",
              bbox_to_anchor=(0.5, -0.14), ncol=3)
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def episode_glow(path, out, cols=8, floor=-4.0):
    d = dict(np.load(path))
    n = len(d["rgb"])
    rows = int(np.ceil(n / cols))
    fig = plt.figure(figsize=(1.9 * cols, 2.05 * rows + 4.2), facecolor=SURFACE)
    gs = fig.add_gridspec(rows + 2, cols, height_ratios=[1] * rows + [1.0, 1.0],
                          hspace=0.32, wspace=0.06, top=0.97)
    for k in range(n):
        ax = fig.add_subplot(gs[k // cols, k % cols])
        w = d["w_sel"][k]
        g = np.clip((np.log10(np.maximum(w, 10 ** floor)) - floor) / -floor, 0, 1)
        gp = np.kron(g.reshape(14, 14), np.ones((16, 16)))
        fr = d["rgb"][k].astype(np.float32) / 255
        lit = fr * (0.18 + 0.82 * gp)[..., None] + (gp ** 2.2)[..., None] * \
            np.array([0.98, 0.70, 0.22]) * 0.40
        ax.imshow(np.clip(lit, 0, 1), interpolation="nearest")
        for idx in np.flatnonzero(d["sel"][k]):
            r_, c_ = divmod(int(idx), 14)
            hit = d["counts"][k][idx] > 0
            ax.add_patch(plt.Rectangle((c_ * 16 - 0.5, r_ * 16 - 0.5), 16, 16, fill=False,
                                       edgecolor=S3 if hit else S1, lw=1.1))
        miss = (d["counts"][k] > 0) & ~d["sel"][k]
        for idx in np.flatnonzero(miss):
            r_, c_ = divmod(int(idx), 14)
            ax.add_patch(plt.Rectangle((c_ * 16 - 0.5, r_ * 16 - 0.5), 16, 16, fill=False,
                                       edgecolor=S2, lw=1.1, ls="--"))
        ax.set_title(f"t={int(d['since'][k])}  K={int(d['K'][k])}  H={d['H_sel'][k]:.2f}",
                     fontsize=6.5, color=INK2, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    t = np.arange(n)
    ax = fig.add_subplot(gs[rows, :])
    ax.plot(t, d["H_sel"], color=S2, lw=2, label="selector entropy H (nats)")
    ax.plot(t, np.log(np.maximum(d["K"], 1)), color=S1, lw=1.6, ls="--",
            label="log K  (K = patches sent)")
    style(ax, "", "nats", "Selector softmax entropy and budget")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, ncol=2)
    ax.set_xlim(-0.5, n - 0.5)
    ax = fig.add_subplot(gs[rows + 1, :])
    wm = d["w_meas"]
    Hm = -(wm * np.log(np.maximum(wm, 1e-12))).sum(1)
    ax.plot(t, Hm, color=S3, lw=2)
    style(ax, "frame", "nats", "Cloud MeasureNet softmax entropy  ·  ≈ log(#patches the "
                               "object straddles)")
    ax.set_xlim(-0.5, n - 0.5)
    fig.suptitle("One episode, every frame  ·  glow = edge softmax (log scale)  ·  "
                 "green = sent & holds object, blue = sent, orange dashed = object missed",
                 color=INK, fontsize=10, x=0.01, ha="left", y=0.99)
    fig.savefig(out, dpi=120, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="outputs/pipeline_eval")
    args = p.parse_args()
    res = load(args.dir)
    sr_vs_bytes(res, os.path.join(args.dir, "sr_vs_bytes.png"))
    entropy_budget(res, os.path.join(args.dir, "entropy_budget.png"))
    timeline(res, os.path.join(args.dir, "timeline.png"))
    sr_vs_delay(res, os.path.join(args.dir, "sr_vs_delay.png"))
    for f in glob.glob(os.path.join(args.dir, "episode*.npz")):
        episode_glow(f, f.replace(".npz", "_glow.png"))
    print("figures written to", args.dir)


if __name__ == "__main__":
    main()
