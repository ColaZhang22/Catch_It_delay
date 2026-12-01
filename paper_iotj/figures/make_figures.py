"""Figures for the IoTJ manuscript, sized for IEEEtran two-column pages.

Reads the closed-loop results written by eval_pipeline.py (nothing is re-run):
    ../../outputs/pipeline_eval/configs/<cfg>.json and <cfg>_steps.npz
    ../../outputs/pipeline_eval/episode100002_tau0.95_noprior.npz
    ../../outputs/pipeline_eval/capacity_stats.json   (tools/capacity_stats.py, Fig. 7)

    ~/miniconda3/envs/dcmm/bin/python paper_iotj/figures/make_figures.py

Writes PDF (for LaTeX) and PNG (for quick viewing) next to this script.
Column width 3.5 in, text width 7.16 in, 8 pt serif text.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import matplotlib                                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                         # noqa: E402
import numpy as np                                      # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

from plot_pipeline import binned, load, rel_time       # noqa: E402

RES_DIR = os.path.join(ROOT, "outputs", "pipeline_eval")
COL, TXT = 3.5, 7.16
INK, INK2, GRID = "#111111", "#4a4a48", "#dcdbd7"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
REF = "#8c8a85"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.3,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
    "savefig.dpi": 300, "figure.dpi": 150,
})


def style(ax, xlabel="", ylabel="", title=""):
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    if title:
        ax.set_title(title, loc="left", color=INK, pad=3)
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, length=2.5)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), bbox_inches="tight",
                    pad_inches=0.02, facecolor="white")
    plt.close(fig)


def wilson_err(r):
    y = r["success_strict"]
    return y, [[max(y - r["ci"][0], 0)], [max(r["ci"][1] - y, 0)]]


# --------------------------------------------------------------------------- #
# Fig. 1  system diagram
# --------------------------------------------------------------------------- #
def system(_res):
    fig = plt.figure(figsize=(TXT, 2.55))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")

    def panel(x, y, w, h, title, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=fc, ec="none"))
        ax.text(x + 1.2, y + h - 1.0, title, ha="left", va="top", fontsize=8,
                fontweight="bold", color=INK)

    def box(x, y, w, h, text, ec=INK2, fc="white", fs=6.8, bold_first=True):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc=fc, ec=ec, lw=0.7))
        lines = text.split("\n")
        n = len(lines)
        for i, ln in enumerate(lines):
            yy = y + h / 2 + (n - 1) * 1.05 - i * 2.1
            ax.text(x + w / 2, yy, ln, ha="center", va="center", fontsize=fs,
                    color=INK, fontweight="bold" if (i == 0 and bold_first) else "normal")

    def arrow(p0, p1, col=INK2, lw=0.9, ls="-", text=None, toff=(0, 1.2), fs=6.3, rad=0.0):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7, lw=lw,
                                     color=col, ls=ls, connectionstyle=f"arc3,rad={rad}",
                                     shrinkA=0, shrinkB=0))
        if text:
            ax.text((p0[0] + p1[0]) / 2 + toff[0], (p0[1] + p1[1]) / 2 + toff[1], text,
                    ha="center", va="bottom", fontsize=fs, color=INK2)

    # panels
    panel(0.5, 1.0, 37.0, 34.0, "Robot (edge device)", "#eef3fb")
    panel(56.0, 1.0, 43.5, 34.0, "Cloud / edge server", "#fdf0e9")

    # edge column
    box(2.0, 24.0, 10.5, 7.0, "RGB-D camera\n224$\\times$224\n25 Hz")
    box(14.5, 24.0, 11.0, 7.0, "Thumbnail\n56$\\times$56\nRGB + 1/depth")
    box(27.5, 24.0, 8.5, 7.0, "Actuators\nbase, arm,\nhand", fs=6.5)
    box(2.0, 13.0, 34.0, 8.0, "Edge selector (CNN, 36 k params, 18.5 MMAC)\n"
        "softmax over 196 patches + one absent class\n"
        "$\\rho_{\\mathrm{abs}}$, renormalized $w$, entropy $H(w)$", ec=S1)
    box(2.0, 3.0, 34.0, 7.5, "Entropy-adaptive budget\n"
        "$K_t$ = smallest top set with mass $\\geq\\tau$\n"
        "$K_t=0$ if $\\rho_{\\mathrm{abs}}>1/2$ (send nothing)", ec=S1)
    arrow((12.5, 27.5), (14.5, 27.5))
    arrow((20.0, 24.0), (20.0, 21.0))
    arrow((19.0, 13.0), (19.0, 10.5))

    # link
    ax.add_patch(Rectangle((38.5, 3.0), 16.5, 30.0, fc="#f6f6f4", ec="none"))
    ax.text(46.75, 31.6, "Wireless link", ha="center", va="top", fontsize=7.5,
            fontweight="bold", color=INK)
    arrow((36.0, 7.0), (58.0, 7.0), col=S2, lw=1.4)
    ax.text(46.75, 8.0, "uplink: $K_t$ RGB-D patches\n$1281\\,K_t$ B + 108 B state",
            ha="center", va="bottom", fontsize=6.3, color=INK)
    ax.text(46.75, 4.0, "one-way delay $d$ steps", ha="center", va="bottom",
            fontsize=6.3, color=S2)
    arrow((58.0, 26.5), (36.0, 26.5), col=INK2, lw=1.0, ls="--")
    ax.text(46.75, 27.3, "downlink: action $a_t$\n(18 floats)", ha="center", va="bottom",
            fontsize=6.3, color=INK)

    # cloud column: serpentine MeasureNet -> measurement -> EKF -> prediction -> policy
    box(58.0, 3.0, 19.5, 9.0, "MeasureNet\nset Transformer over $K_t$\ntokens + per-patch mask",
        ec=S2)
    box(79.5, 3.0, 19.0, 9.0, "Measurement\n$(u,v,z,\\sigma_{uv},\\sigma_z,$ found$)$\n"
        "$\\rightarrow$ world frame, cov. $\\Sigma_t$")
    box(79.5, 14.5, 19.0, 7.5, "Physics EKF\n$x=[p,v,k,g]$\nstatic / flight / attached",
        ec=S3)
    box(58.0, 14.5, 19.5, 7.5, "Delay compensation\npredict $d$ steps ahead;\n"
        "in hand: fresh wrist pose", ec=S3)
    box(58.0, 24.0, 40.5, 8.0, "Frozen control policy $\\pi_T$ (trained on true state)\n"
        "input: proprioception + estimated object position/velocity")
    arrow((77.5, 7.5), (79.5, 7.5))
    arrow((89.0, 12.0), (89.0, 14.5))
    arrow((79.5, 18.25), (77.5, 18.25))
    arrow((67.75, 22.0), (67.75, 24.0))
    save(fig, "fig_system")


# --------------------------------------------------------------------------- #
# Fig. 2  rate vs success
# --------------------------------------------------------------------------- #
def rate(res):
    fig, ax = plt.subplots(figsize=(COL, 2.55))
    t = res["truth"]["success_strict"]
    ax.axhspan(t - 0.05, t, color=GRID, alpha=0.7, lw=0)
    ax.axhline(t, color=INK2, lw=0.9)
    ax.text(3.2e5, t + 0.012, f"teacher, true state ({t:.3f})", ha="right", va="bottom",
            fontsize=6.5, color=INK2)
    fixed = ["top1", "top2", "top4", "top8"]
    adapt = ["tau0.8", "tau0.9", "tau0.95", "tau0.99"]
    for names, col, mk, lab in ((fixed, S1, "o", "fixed $K$ (top-$K$)$^\\dagger$"),
                                (adapt, S2, "s", "adaptive $K(\\tau)$$^\\dagger$")):
        xs = [res[n]["bytes_image"] for n in names]
        ys = [res[n]["success_strict"] for n in names]
        ax.plot(xs, ys, color=col, lw=1.0, zorder=2)
        for i, n in enumerate(names):
            y, e = wilson_err(res[n])
            ax.errorbar([res[n]["bytes_image"]], [y], yerr=e, color=col, marker=mk, ms=3.5,
                        capsize=1.5, lw=0, elinewidth=0.7, mec="white", mew=0.5,
                        label=lab if i == 0 else None, zorder=3)
    for name, lab, mk, col, hollow, ms in (
            ("tau0.95_noprior", "proposed: $K(0.95)$, uplink only", "*", S2, False, 8),
            ("oracle", "oracle patches", "D", S3, False, 3.5),
            ("full", "full RGB-D frame", "^", REF, False, 4),
            ("rand16", "16 random patches", "v", REF, True, 4)):
        y, e = wilson_err(res[name])
        ax.errorbar([res[name]["bytes_image"]], [y], yerr=e, color=col, marker=mk, ms=ms,
                    capsize=1.5, lw=0, elinewidth=0.7, mfc="white" if hollow else col,
                    mec=col if hollow else "white", mew=0.6, label=lab, zorder=4)
    for n, off in (("top1", (2, -10)), ("top8", (-6, -11))):
        ax.annotate(f"$K$={n[3:]}", (res[n]["bytes_image"], res[n]["success_strict"]),
                    xytext=off, textcoords="offset points", fontsize=6.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(800, 4e5)
    ax.set_ylim(0, 1)
    style(ax, "uplink image payload per frame (bytes, log scale)", "success rate")
    # inset: the 1-3 KB knee on a linear axis
    ins = ax.inset_axes([0.52, 0.25, 0.45, 0.36])
    ins.axhline(t, color=INK2, lw=0.7)
    for names, col, mk in ((fixed[:2], S1, "o"), (adapt, S2, "s")):
        ins.plot([res[n]["bytes_image"] for n in names],
                 [res[n]["success_strict"] for n in names], color=col, lw=0.8, marker=mk,
                 ms=2.5, mec="white", mew=0.4)
    for name, mk, col, ms in (("tau0.95_noprior", "*", S2, 7), ("oracle", "D", S3, 3)):
        ins.plot([res[name]["bytes_image"]], [res[name]["success_strict"]], marker=mk,
                 color=col, ms=ms, mec="white", mew=0.5, lw=0)
    for n, txt, off in (("tau0.8", "$\\tau$=0.8", (-4, 5)), ("tau0.99", "$\\tau$=0.99", (0, -10)),
                        ("top1", "$K$=1 (to $K$=2)", (4, -2)),
                        ("tau0.95_noprior", "proposed", (-14, 6)), ("oracle", "oracle", (2, 4))):
        ins.annotate(txt, (res[n]["bytes_image"], res[n]["success_strict"]), xytext=off,
                     textcoords="offset points", fontsize=5.5, color=INK2)
    ins.set_xlim(1000, 3000)
    ins.set_ylim(0.70, 0.88)
    ins.set_xticks([1000, 2000, 3000])
    ins.set_yticks([0.7, 0.8])
    ins.tick_params(labelsize=5.5, length=1.5, colors=INK2)
    ins.grid(True, color=GRID, lw=0.4)
    for sp in ins.spines.values():
        sp.set_linewidth(0.4)
        sp.set_color(INK2)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              handletextpad=0.3, columnspacing=0.8, borderaxespad=0.1)
    save(fig, "fig_rate")


# --------------------------------------------------------------------------- #
# Fig. 3  entropy -> budget -> coverage -> error
# --------------------------------------------------------------------------- #
def entropy(res):
    cfgs = [("tau0.95_noprior", S2, "adaptive $K(0.95)$"),
            ("top1", S1, "fixed $K=1$"), ("top2", S3, "fixed $K=2$")]
    edges = np.linspace(0, 1.8, 10)
    mid = 0.5 * (edges[1:] + edges[:-1])
    fig, axs = plt.subplots(1, 4, figsize=(TXT, 1.85), gridspec_kw={"wspace": 0.42})
    a = res["tau0.95_noprior"]["steps"]
    vis = (a["visible"] > 0.5) & (a["n_pix"] >= 2) & np.isfinite(a["H_sel"])
    axs[0].bar(mid, np.histogram(a["H_sel"][vis], edges)[0] / vis.sum(),
               width=(edges[1] - edges[0]) * 0.85, color=S2, alpha=0.85)
    style(axs[0], "edge entropy $H$ (nats)", "share of visible frames", "(a)")
    for name, col, lab in cfgs:
        s = res[name]["steps"]
        v = (s["visible"] > 0.5) & (s["n_pix"] >= 2) & np.isfinite(s["H_sel"])
        h = s["H_sel"][v]
        k, _ = binned(h, s["K"][v], edges)
        c, _ = binned(h, s["cover"][v], edges)
        ok = v & (s["found_p"] > 0.5)
        e, _ = binned(s["H_sel"][ok], s["e_3d"][ok] * 1000, edges, np.median)
        kw = dict(color=col, lw=1.1, marker="o", ms=2.5, label=lab)
        axs[1].plot(mid, k, **kw)
        axs[2].plot(mid, c, **kw)
        axs[3].plot(mid, e, **kw)
    axs[1].plot(mid, np.exp(mid), color=INK2, lw=0.8, ls=":", label="$e^{H}$")
    style(axs[1], "edge entropy $H$ (nats)", "patches sent $K$", "(b)")
    style(axs[2], "edge entropy $H$ (nats)", "object pixels covered", "(c)")
    style(axs[3], "edge entropy $H$ (nats)", "3-D meas. error, median (mm)", "(d)")
    axs[1].set_ylim(0.5, 5.5)
    axs[2].set_ylim(0.3, 1.02)
    axs[3].set_ylim(0, 12)
    for ax in axs:
        ax.set_xlim(-0.05, 1.85)
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", bbox_to_anchor=(0.6, 0.98), ncol=4,
               handletextpad=0.4, columnspacing=1.2)
    save(fig, "fig_entropy")


# --------------------------------------------------------------------------- #
# Fig. 4  over an episode
# --------------------------------------------------------------------------- #
def mean_by_step(s, key, t, filt=None, scale=1.0):
    sc = rel_time(s)
    out = []
    for tt in t:
        m = sc == tt
        v = s[key][m] * scale
        if filt is not None:
            v = v[filt(s, m)]
        out.append(np.nanmean(v) if np.isfinite(v).sum() >= 20 else np.nan)
    return np.array(out)


def timeline(res):
    t = np.arange(-6, 25)
    rows = [("H_sel", "edge $H$ (nats)", None, 1.0),
            ("K", "patches $K$", None, 1.0),
            ("e_3d", "meas. err. (mm)", lambda s, m: s["found_p"][m] > 0.5, 1000.0),
            ("e_vel", "vel. err. (m/s)", None, 1.0)]
    fig, axs = plt.subplots(len(rows), 1, figsize=(COL, 3.9), sharex=True,
                            gridspec_kw={"hspace": 0.18})
    for (key, lab, filt, sc), ax in zip(rows, axs):
        for name, col, ll in (("tau0.95_noprior", S2, "adaptive $K(0.95)$"),
                              ("top1", S1, "fixed $K=1$")):
            ax.plot(t, mean_by_step(res[name]["steps"], key, t, filt, sc), color=col, lw=1.1,
                    label=ll)
        ax.axvline(0, color=INK2, lw=0.6, ls=":")
        ax.axvspan(16.5, 22.5, color=GRID, alpha=0.6, lw=0)
        style(ax, "", lab)
        ax.yaxis.set_label_coords(-0.12, 0.5)
    axs[2].set_yscale("log")
    axs[3].set_yscale("log")
    axs[1].text(19.5, 2.75, "contact", ha="center", va="top", fontsize=6.5, color=INK2)
    axs[0].legend(frameon=False, loc="upper left", ncol=2, handletextpad=0.3)
    axs[-1].set_xlabel("control steps since release (40 ms each)")
    save(fig, "fig_timeline")


# --------------------------------------------------------------------------- #
# Fig. 5  one episode
# --------------------------------------------------------------------------- #
def episode(_res, floor=-4.0):
    d = dict(np.load(os.path.join(RES_DIR, "episode100002_tau0.95_noprior.npz")))
    since = d["since"].astype(int)
    held = int(np.flatnonzero(since == -1)[5])
    picks = [held] + [int(np.flatnonzero(since == s)[0]) for s in (0, 2, 4, 10, 17, 19, 27)]
    fig = plt.figure(figsize=(TXT, 2.25))
    gs = fig.add_gridspec(2, len(picks), height_ratios=[1.0, 0.95], hspace=0.30, wspace=0.05)
    for j, k in enumerate(picks):
        ax = fig.add_subplot(gs[0, j])
        w = d["w_sel"][k]
        g = np.clip((np.log10(np.maximum(w, 10 ** floor)) - floor) / -floor, 0, 1)
        gp = np.kron(g.reshape(14, 14), np.ones((16, 16)))
        fr = d["rgb"][k].astype(np.float32) / 255
        lit = fr * (0.22 + 0.78 * gp)[..., None] + (gp ** 2.2)[..., None] * \
            np.array([0.98, 0.70, 0.22]) * 0.40
        ax.imshow(np.clip(lit, 0, 1), interpolation="nearest")
        for idx in np.flatnonzero(d["sel"][k]):
            r_, c_ = divmod(int(idx), 14)
            hit = d["counts"][k][idx] > 0
            ax.add_patch(Rectangle((c_ * 16 - 0.5, r_ * 16 - 0.5), 16, 16, fill=False,
                                   edgecolor=S3 if hit else S1, lw=0.8))
        for idx in np.flatnonzero((d["counts"][k] > 0) & ~d["sel"][k]):
            r_, c_ = divmod(int(idx), 14)
            ax.add_patch(Rectangle((c_ * 16 - 0.5, r_ * 16 - 0.5), 16, 16, fill=False,
                                   edgecolor=S2, lw=0.8, ls="--"))
        tl = "held" if since[k] < 0 else f"$t$={since[k]}"
        ax.set_title(f"{tl}\n$K$={int(d['K'][k])}, $H$={d['H_sel'][k]:.2f}", fontsize=6.5,
                     color=INK, pad=2, linespacing=1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    ax = fig.add_subplot(gs[1, :])
    x = np.arange(len(since))
    ax.plot(x, d["H_sel"], color=S2, lw=1.1, label="edge entropy $H$")
    ax.plot(x, np.log(np.maximum(d["K"], 1)), color=S1, lw=1.0, ls="--",
            label="$\\log K$ (0 when $K\\leq 1$)")
    zero = d["K"] == 0
    ax.scatter(x[zero], np.zeros(zero.sum()) - 0.35, marker="|", color=INK2, s=12,
               label="$K=0$ (nothing sent)")
    for k in picks:
        ax.axvline(k, color=GRID, lw=0.6, zorder=0)
    rel = int(np.flatnonzero(since == 0)[0])
    ax.set_xticks(x[::5])
    ax.set_xticklabels([str(v) for v in (x[::5] - rel)])
    style(ax, "control steps since release", "nats")
    ax.set_xlim(-0.5, len(x) - 0.5)
    ax.set_ylim(-0.7, 5.4)
    ax.legend(frameon=False, loc="upper left", ncol=1, handletextpad=0.3, labelspacing=0.2)
    save(fig, "fig_episode")


# --------------------------------------------------------------------------- #
# Fig. 6  uplink delay
# --------------------------------------------------------------------------- #
def delay(res):
    base, D = "tau0.95_noprior", (0, 1, 2, 3)
    series = [([f"{base}_d{d}" for d in D], S2, "s", "pipeline + EKF prediction"),
              ([f"{base}_d0"] + [f"{base}_d{d}_nocomp" for d in D[1:]], S1, "o",
               "pipeline, stale estimate"),
              (["truth"] + [f"truth_d{d}" for d in D[1:]], S3, "D", "true state, stale")]
    fig, (ax, az) = plt.subplots(1, 2, figsize=(TXT, 2.15),
                                 gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.26})
    for j, (names, col, mk, lab) in enumerate(series):
        xs = [40 * d + 2.2 * (j - 1) for d in D]
        ys, lo, hi = [], [], []
        for n in names:
            y, e = wilson_err(res[n])
            ys.append(y)
            lo.append(e[0][0])
            hi.append(e[1][0])
        ax.errorbar(xs, ys, yerr=[lo, hi], color=col, marker=mk, ms=3.5, capsize=1.5,
                    lw=1.1, elinewidth=0.7, mec="white", mew=0.5, label=lab, zorder=3)
    ax.set_xticks([40 * d for d in D])
    ax.set_xlim(-10, 132)
    ax.set_ylim(0.2, 0.95)
    style(ax, "one-way uplink delay (ms)", "success rate", "(a)")
    ax.legend(frameon=False, loc="lower left", handletextpad=0.3)
    ramp = ("#f7c4a8", "#f1955f", "#d9561f", "#8f3510")
    t = np.arange(-4, 24)
    for d in D:
        az.plot(t, mean_by_step(res[f"{base}_d{d}"]["steps"], "e_pos", t, None, 100.0),
                color=ramp[d], lw=1.1, label=f"predicted, {40 * d} ms")
    az.plot(t, mean_by_step(res[f"{base}_d3_nocomp"]["steps"], "e_pos", t, None, 100.0),
            color=S1, lw=1.0, ls="--", label="stale, 120 ms")
    az.axvline(0, color=INK2, lw=0.6, ls=":")
    az.axvspan(16.5, 22.5, color=GRID, alpha=0.6, lw=0)
    az.set_yscale("log")
    style(az, "control steps since release", "position error to policy (cm)", "(b)")
    az.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), handletextpad=0.3)
    save(fig, "fig_delay")


# --------------------------------------------------------------------------- #
# Fig. 7  capacity-limited uplink: the delay follows from the payload
# --------------------------------------------------------------------------- #
CAPS = (0.25, 0.5, 1, 2, 5, 10, 20, 50, 100)


def capacity(_res):
    """Reads ../../outputs/pipeline_eval/capacity_stats.json (tools/capacity_stats.py):
    per capacity the mean over the runs of a configuration (replicates and
    capacities with an identical schedule pooled), Wilson 95% interval for 300
    episodes, the individual runs, and the age of the newest frame in flight."""
    st = json.load(open(os.path.join(RES_DIR, "capacity_stats.json")))["capacity"]
    series = [("full", REF, "^", "-", False, "full RGB-D frame"),
              ("top4", S3, "D", "-", False, "fixed $K=4$"),
              ("top1", S1, "o", "-", False, "fixed $K=1$"),
              ("prop16", S2, "s", "--", True, "proposed, $K_{\\max}=16$"),
              ("propfit", S2, "*", "-", False, "proposed, $K_{\\max}(C)$")]
    fig, (ax, az) = plt.subplots(1, 2, figsize=(TXT, 2.35),
                                 gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.24})
    t = json.load(open(os.path.join(RES_DIR, "configs", "truth.json")))["success_strict"]
    ax.axhline(t, color=INK2, lw=0.8)
    ax.text(0.22, t + 0.012, f"teacher, true state ({t:.3f})", ha="left", va="bottom",
            fontsize=6.5, color=INK2)
    for key, col, mk, ls, hollow, lab in series:
        caps = [c for c in CAPS if str(c) in st[key] or f"{c}.0" in st[key]]
        ent = [st[key].get(str(c), st[key].get(f"{c}.0")) for c in caps]
        ys = [e["sr"] for e in ent]
        lo = [e["sr"] - e["wilson"][0] for e in ent]
        hi = [e["wilson"][1] - e["sr"] for e in ent]
        big = mk == "*"
        kw = dict(color=col, marker=mk, ms=7 if big else 3.6, mew=0.6,
                  mfc="white" if hollow else col, mec=col if hollow else "white",
                  zorder=4 if big else 3)
        ax.errorbar(caps, ys, yerr=[lo, hi], ls=ls, lw=1.2 if big else 1.0, capsize=1.5,
                    elinewidth=0.6, label=lab, **kw)
        for c, e in zip(caps, ent):
            if len(e["sr_runs"]) > 1:
                ax.scatter([c] * len(e["sr_runs"]), e["sr_runs"], s=5, color=col, alpha=0.45,
                           lw=0, zorder=2)
        az.plot(caps, [40 * e["age_flight_steps"] for e in ent], ls=ls,
                lw=1.2 if big else 1.0, **kw)
    for a in (ax, az):
        a.set_xscale("log")
        a.set_xlim(0.2, 125)
        a.set_xticks(CAPS)
        a.set_xticklabels(["0.25", "0.5", "1", "2", "5", "10", "20", "50", "100"])
        a.minorticks_off()
        a.axvline(50.2, color=INK2, lw=0.6, ls=":")
    ax.text(56, 0.03, "50.2 Mb/s:\nfull frame\nat 25 Hz", ha="left", va="bottom",
            fontsize=6.0, color=INK2, linespacing=1.0)
    ax.set_ylim(0, 0.95)
    style(ax, "uplink capacity $C$ (Mb/s, log scale)", "success rate", "(a)")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=5,
               handletextpad=0.3, columnspacing=1.2, borderaxespad=0.0)
    az.set_yscale("log")
    az.set_yticks([40, 100, 200, 500, 1000])
    az.set_yticklabels(["40", "100", "200", "500", "1000"])
    style(az, "uplink capacity $C$ (Mb/s, log scale)",
          "age of newest frame in flight (ms)", "(b)")
    save(fig, "fig_capacity")


if __name__ == "__main__":
    res = load(RES_DIR)
    which = sys.argv[1:] or ["system", "rate", "entropy", "timeline", "episode", "delay",
                             "capacity"]
    for w in which:
        globals()[w](res)
        print("wrote", w)
