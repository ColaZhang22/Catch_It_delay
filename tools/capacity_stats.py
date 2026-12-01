"""Pool replicate runs and compare configurations (capacity study + zero delay).

GPU inference is not bit-exact between runs and the closed loop amplifies it,
so one configuration run twice gives different per-episode outcomes. Every
statistic here therefore works on per-episode outcomes averaged over the runs
of a configuration, and compares two configurations with a paired bootstrap
and a sign-flip permutation test over the 300 test episodes.

Runs of the same computation are pooled:
  * replicates  <name>_r2, <name>_r3, ...
  * schedules that do not change with C (see run_link.sh), e.g. the proposed
    rule at C >= 2 Mb/s: every frame one step late, none skipped, which is the
    same computation as the fixed one-step delay (tau0.95_noprior_d1)

    ~/miniconda3/envs/dcmm/bin/python tools/capacity_stats.py
writes outputs/pipeline_eval/capacity_stats.json (used by the paper figure).
"""
from __future__ import annotations

import glob
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(ROOT, "outputs", "pipeline_eval", "configs")
OUT = os.path.join(ROOT, "outputs", "pipeline_eval", "capacity_stats.json")
CAPS = (0.25, 0.5, 1, 2, 5, 10, 20, 50, 100)

P_STEP = ["tau0.95_noprior_d1", "tau0.95_noprior_c100", "tau0.95_noprior_c2",
          "tau0.95_noprior_fit_c2"]        # proposed, every frame one step late
# {capacity threshold: base names}; a capacity uses the largest threshold <= it
SERIES = {
    "full": {2: ["full_c2"], 5: ["full_c5"], 10: ["full_c10"], 20: ["full_c20"],
             50: ["full_c50"], 100: ["full_c100"]},
    "top4": {0.25: ["top4_noprior_c0.25"], 0.5: ["top4_noprior_c0.5"],
             1: ["top4_noprior_c1"], 2: ["top4_noprior_c100"]},
    "top1": {0.25: ["top1_noprior_c0.25"], 0.5: ["top1_noprior_c100"]},
    "prop16": {0.25: ["tau0.95_noprior_c0.25"], 0.5: ["tau0.95_noprior_c0.5"],
               1: ["tau0.95_noprior_c1"], 2: P_STEP},
    "propfit": {0.25: ["tau0.95_noprior_fit_c0.25"], 0.5: ["tau0.95_noprior_fit_c0.5"],
                1: ["tau0.95_noprior_fit_c1"], 2: P_STEP},
}
ZERO = {"full": ["full"], "proposed": ["tau0.95_noprior"], "top1": ["top1"]}


def load_all():
    res = {}
    for f in glob.glob(os.path.join(CFG, "*.json")):
        r = json.load(open(f))
        res[r["name"]] = r
    return res


def runs_of(res, bases):
    """All runs of these base names, replicates included, in a stable order."""
    out = []
    for b in bases:
        names = [b] + sorted((n for n in res if n.startswith(b + "_r")
                              and n[len(b) + 2:].isdigit()), key=lambda n: int(n[len(b) + 2:]))
        out += [n for n in names if n in res]
    return out


def outcome_matrix(res, names, seeds):
    return np.array([[float(res[n]["per_episode"][s]) for n in names] for s in seeds])


def wilson(p, n, z=1.96):
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(c - h, 0.0), min(c + h, 1.0)


def compare(a, b, n_boot=10000, seed=0):
    """a, b: per-episode mean outcomes (same episodes). Returns mean(b - a),
    bootstrap 95% CI over episodes and a two-sided sign-flip p-value."""
    rng = np.random.RandomState(seed)
    d = b - a
    n = len(d)
    boots = d[rng.randint(0, n, size=(n_boot, n))].mean(1)
    flips = (d[None, :] * rng.choice([-1.0, 1.0], size=(n_boot, n))).mean(1)
    p = (np.sum(np.abs(flips) >= abs(d.mean()) - 1e-12) + 1) / (n_boot + 1)
    return float(d.mean()), [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], float(p)


def main():
    res = load_all()
    seeds = sorted(res["truth"]["per_episode"], key=int)
    out = {"capacity": {}, "zero_delay": {}, "compare": {}}
    vec = {}
    for key, steps in SERIES.items():
        out["capacity"][key] = {}
        th = sorted(steps)
        for c in CAPS:
            if c < th[0]:
                continue
            bases = steps[max(t for t in th if t <= c)]
            names = runs_of(res, bases)
            if not names:
                continue
            M = outcome_matrix(res, names, seeds)
            m = M.mean(1)
            age = float(np.mean([res[n]["age_mean_flight"] if "age_mean_flight" in res[n]
                                 else res[n]["config"].get("delay", 0) for n in names]))
            lo, hi = wilson(float(m.mean()), len(seeds))
            out["capacity"][key][str(c)] = {
                "runs": names, "sr_runs": [float(x) for x in M.mean(0)],
                "sr": float(m.mean()), "wilson": [lo, hi], "age_flight_steps": age,
                "sent_frac": float(np.mean([res[n].get("sent_frac", 1.0) for n in names])),
            }
            vec[(key, c)] = m
    for c in CAPS:
        for other in ("full", "top1", "top4", "prop16"):
            if ("propfit", c) in vec and (other, c) in vec:
                out["compare"][f"propfit_vs_{other}@{c}"] = compare(vec[(other, c)], vec[("propfit", c)])
    for key, bases in ZERO.items():
        names = runs_of(res, bases)
        M = outcome_matrix(res, names, seeds)
        out["zero_delay"][key] = {"runs": names, "sr_runs": [float(x) for x in M.mean(0)],
                                  "sr": float(M.mean())}
        vec[("zero", key)] = M.mean(1)
    for a, b in (("full", "proposed"), ("top1", "proposed"), ("top1", "full")):
        out["compare"][f"zero:{b}_vs_{a}"] = compare(vec[("zero", a)], vec[("zero", b)])
    # spread of one computation: the pooled proposed runs at C >= 2 Mb/s
    names = runs_of(res, P_STEP)
    out["one_step_runs"] = {n: res[n]["success_strict"] for n in names}
    json.dump(out, open(OUT, "w"), indent=1)

    print("success rate (mean over runs; number of runs)")
    print(f"{'C Mb/s':>7} " + " ".join(f"{k:>14}" for k in SERIES))
    for c in CAPS:
        row = []
        for k in SERIES:
            e = out["capacity"][k].get(str(c))
            row.append(f"{e['sr']:.3f} ({len(e['runs'])})" if e else "-")
        print(f"{c:>7} " + " ".join(f"{x:>14}" for x in row))
    print("\nage of newest frame in flight (steps of 40 ms)")
    for c in CAPS:
        row = [f"{out['capacity'][k][str(c)]['age_flight_steps']:.2f}" if str(c) in out["capacity"][k]
               else "-" for k in SERIES]
        print(f"{c:>7} " + " ".join(f"{x:>14}" for x in row))
    print("\npaired comparisons: mean diff (pp), 95% bootstrap CI, sign-flip p")
    for k, (d, ci, p) in out["compare"].items():
        print(f"  {k:28s} {100 * d:+6.1f}  [{100 * ci[0]:+6.1f}, {100 * ci[1]:+6.1f}]  p={p:.4f}")
    print("\nzero delay:", {k: (round(v["sr"], 3), [round(x, 3) for x in v["sr_runs"]])
                           for k, v in out["zero_delay"].items()})
    print("one-step runs of the proposed rule:", {k: round(v, 3) for k, v in out["one_step_runs"].items()})
    print("\nLaTeX rows for tab:capacity")
    for c in sorted(CAPS, reverse=True):
        cells = []
        for k in ("full", "top4", "top1", "prop16", "propfit"):
            e = out["capacity"][k].get(str(c))
            if e is None:
                cells.append("--")
            else:
                n = len(e["runs"])
                cells.append(f"{e['sr']:.3f}" + (f" ({n})" if n > 1 else ""))
        lab = f"{c:g}"
        print(f"{lab:<5}& " + " & ".join(cells) + " \\\\")


if __name__ == "__main__":
    main()
