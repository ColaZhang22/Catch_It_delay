"""Step 0: how accurate does the cloud's object-state estimate have to be?

The teacher is frozen, so its tolerance to errors in the object state can be
measured directly: corrupt s^o in controlled ways and replay the fixed episode
set. The result is the error budget the cloud predictor has to meet (and the
weighting its loss should use). No learned model is involved.

Corruptions are applied in metric space to the 6 object dims (relative position
3, velocity 3) before normalisation; proprioception is left untouched.

    pos=<m>      per-axis Gaussian std on position
    vel=<m/s>    per-axis Gaussian std on velocity
    vscale=<f>   multiplicative velocity bias (0.9 = 10% too slow)
    delay=<k>    object state is k control steps old (40 ms each)
    rho=<f>      AR(1) coefficient of the noise across steps; 0 = i.i.d.,
                 0.9 ~ the slowly drifting error a recurrent estimator makes.
                 The marginal std stays pos/vel whatever rho is.

Every config replays the same episode seeds, and the env injects no noise of its
own (k_obs_* = k_act = 0, obs delay off), so arms are exactly paired: each
config is compared to the clean run with an exact McNemar test.

    python eval_state_noise.py --sweep default --episodes 300
    python eval_state_noise.py --configs "pos=0.05" "vel=0.2,rho=0.9" "delay=2"
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import time

import numpy as np
import torch

import visual_common as vc
from eval_visual_policy import wilson

OBJ = slice(12, 18)          # raw-state indices of object pos (12:15) and vel (15:18)

# Per-axis stds. For 3-D Gaussian noise the mean L2 error is ~1.60x the
# per-axis std, so pos=0.06 / vel=0.23 match the current recurrent model's
# measured 0.100 m / 0.372 m/s (PIPELINE.md 6.3).
SWEEPS = {
    "default": [
        "clean",
        "pos=0.01", "pos=0.02", "pos=0.05", "pos=0.1",
        "vel=0.05", "vel=0.1", "vel=0.2", "vel=0.4",
        "pos=0.02,rho=0.9", "pos=0.05,rho=0.9",
        "vel=0.1,rho=0.9", "vel=0.2,rho=0.9",
        "vscale=0.8", "vscale=0.9", "vscale=1.1", "vscale=1.2",
        "delay=1", "delay=2", "delay=3", "delay=5",
        "pos=0.06,vel=0.23,rho=0.9",          # ~ current recurrent model
    ],
    "smoke": ["clean", "pos=0.05", "delay=2"],
}

KEYS = {"pos": float, "vel": float, "vscale": float, "delay": int, "rho": float}
DEFAULTS = {"pos": 0.0, "vel": 0.0, "vscale": 1.0, "delay": 0, "rho": 0.0}


def parse_config(spec: str) -> dict:
    cfg = dict(DEFAULTS)
    if spec.strip() not in ("", "clean"):
        for item in spec.split(","):
            k, v = item.split("=")
            k = k.strip()
            if k not in KEYS:
                raise ValueError(f"unknown key {k!r} in {spec!r}; use {list(KEYS)}")
            cfg[k] = KEYS[k](v)
    if not 0.0 <= cfg["rho"] < 1.0:
        raise ValueError("rho must be in [0, 1)")
    return cfg


def config_name(cfg: dict) -> str:
    parts = [f"{k}={cfg[k]:g}" for k in KEYS if cfg[k] != DEFAULTS[k]]
    return ",".join(parts) or "clean"


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Two-sided exact McNemar on paired booleans. Returns (a-only, b-only, p)."""
    n01 = int((a & ~b).sum())
    n10 = int((~a & b).sum())
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return n01, n10, min(1.0, 2 * tail)


class Corruptor:
    """Delay + (optionally correlated) Gaussian noise + velocity bias, per env."""

    def __init__(self, cfg: dict, n_env: int, seed: int):
        self.cfg, self.n = cfg, n_env
        self.rng = np.random.RandomState(seed)      # never touches the env stream
        self.sigma = np.array([cfg["pos"]] * 3 + [cfg["vel"]] * 3, dtype=np.float64)
        self.hist = [collections.deque(maxlen=cfg["delay"] + 1) for _ in range(n_env)]
        self.err = self.rng.normal(size=(n_env, 6)) * self.sigma

    def reset(self, i: int):
        self.hist[i].clear()
        self.err[i] = self.rng.normal(size=6) * self.sigma

    def __call__(self, obj: np.ndarray) -> np.ndarray:
        rho = self.cfg["rho"]
        self.err = rho * self.err + math.sqrt(1 - rho * rho) * \
            self.rng.normal(size=(self.n, 6)) * self.sigma
        out = np.empty_like(obj)
        for i in range(self.n):
            self.hist[i].append(obj[i].copy())
            out[i] = self.hist[i][0]                # oldest kept = k steps ago
        out[:, 3:] *= self.cfg["vscale"]
        return (out + self.err).astype(np.float32)


@torch.no_grad()
def run_config(env, teacher, track_norm, hand_norm, cfg, args, device):
    n_env = len(env.envs)
    quota = math.ceil(args.episodes / n_env)
    # each env replays its own slice of the seed list; spares keep it busy
    # after its quota is met (those episodes are not counted)
    seeds = list(range(n_env * (quota + 4)))
    for i, e in enumerate(env.envs):
        e.unwrapped.episode_seed_queue = seeds[i::n_env]
    np.random.seed(args.seed)
    obs, _ = env.reset()

    corrupt = Corruptor(cfg, n_env, args.noise_seed)
    done_count = np.zeros(n_env, dtype=int)
    touched = np.zeros(n_env, dtype=bool)
    outcomes = {}                       # episode seed -> (strict, loose)
    pos_err, vel_err = [], []

    while (done_count < quota).any():
        state = vc.raw_state(obs).copy()
        cur_seed = [e.unwrapped.episode_seed for e in env.envs]
        true_obj = state[:, OBJ].copy()
        state[:, OBJ] = corrupt(true_obj)
        diff = state[:, OBJ] - true_obj
        active = done_count < quota
        pos_err.extend(np.linalg.norm(diff[active, :3], axis=1))
        vel_err.extend(np.linalg.norm(diff[active, 3:], axis=1))

        norm = vc.normalize(torch.from_numpy(state).to(device), track_norm, hand_norm)
        action = vc.policy_mu(teacher, norm)

        # step_touch survives the auto-reset; only count it after release
        touched |= np.array([e.unwrapped.step_touch and e.unwrapped.object_throw
                             for e in env.envs])
        obs, _, terminated, truncated, _ = env.step(vc.action_to_dict(action))
        done = np.logical_or(terminated, truncated)
        # gymnasium 0.29 SyncVectorEnv auto-resets inside step(): obs is already
        # the next episode's first frame, so the seed was read before stepping
        for i in np.flatnonzero(done):
            if done_count[i] < quota:
                outcomes[cur_seed[i]] = (bool(touched[i] and truncated[i]),
                                         bool(truncated[i]))
                done_count[i] += 1
            touched[i] = False
            corrupt.reset(i)

    return outcomes, float(np.mean(pos_err)), float(np.mean(vel_err))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sweep", choices=sorted(SWEEPS), default=None)
    p.add_argument("--configs", nargs="*", default=None,
                   help='e.g. "pos=0.05" "vel=0.2,rho=0.9" "delay=2"; "clean" is always run')
    p.add_argument("--checkpoint", default="assets/models/catch_two_stage.pth")
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--env-time", type=float, default=2.5)
    p.add_argument("--construct-seed", type=int, default=4242,
                   help="pins the per-env object shape, drawn at construction")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--noise-seed", type=int, default=0)
    p.add_argument("--tolerance", type=float, default=0.05,
                   help="allowed drop in strict SR vs clean (epsilon in PIPELINE.md 1.3)")
    p.add_argument("--out", default="outputs/state_noise")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    specs = list(SWEEPS[args.sweep]) if args.sweep else []
    specs += args.configs or []
    if not specs:
        p.error("give --sweep or --configs")
    cfgs, seen = [parse_config("clean")], {"clean"}
    for s in specs:
        c = parse_config(s)
        if config_name(c) not in seen:
            seen.add(config_name(c))
            cfgs.append(c)

    os.makedirs(os.path.join(args.out, "configs"), exist_ok=True)
    device = torch.device(args.device)
    teacher, track_norm, hand_norm = vc.build_teacher(args.checkpoint, device)
    np.random.seed(args.construct_seed)       # object shapes are drawn at construction
    env = vc.make_image_env(args.num_envs, 224, args.env_time)
    print(f"{len(cfgs)} configs x {args.episodes} episodes, {args.num_envs} envs")

    results = []
    for cfg in cfgs:
        name = config_name(cfg)
        path = os.path.join(args.out, "configs", f"{name}.json")
        if os.path.exists(path) and not args.overwrite:
            with open(path) as f:
                results.append(json.load(f))
            print(f"[skip] {name} (cached)")
            continue
        t0 = time.time()
        outcomes, pe, ve = run_config(env, teacher, track_norm, hand_norm,
                                      cfg, args, device)
        n = len(outcomes)
        strict = sum(o[0] for o in outcomes.values())
        loose = sum(o[1] for o in outcomes.values())
        ps, lo, hi = wilson(strict, n)
        r = {"name": name, **cfg, "episodes": n,
             "success_strict": ps, "success_strict_ci": [lo, hi],
             "success_loose": loose / n,
             "pos_err_m": pe, "vel_err_ms": ve,
             "seconds": time.time() - t0,
             "per_episode": {str(k): v[0] for k, v in sorted(outcomes.items())}}
        with open(path, "w") as f:
            json.dump(r, f, indent=1)
        results.append(r)
        print(f"{name:32s} SR {ps:.3f} [{lo:.3f},{hi:.3f}]  "
              f"|e_p| {pe:.3f} m  |e_v| {ve:.3f} m/s  ({r['seconds']:.0f}s)")
    env.close()

    # paired comparison against clean, on the seeds both runs completed
    base = results[0]
    rows = []
    for r in results:
        common = sorted(set(base["per_episode"]) & set(r["per_episode"]), key=int)
        a = np.array([base["per_episode"][s] for s in common])
        b = np.array([r["per_episode"][s] for s in common])
        lost, gained, pval = mcnemar_exact(a, b)
        drop = base["success_strict"] - r["success_strict"]
        rows.append({
            "config": r["name"], "SR_strict": round(r["success_strict"], 3),
            "CI_lo": round(r["success_strict_ci"][0], 3),
            "CI_hi": round(r["success_strict_ci"][1], 3),
            "drop_pp": round(100 * drop, 1),
            "within_tol": drop <= args.tolerance,
            "lost": lost, "gained": gained, "mcnemar_p": round(pval, 4),
            "pos_err_m": round(r["pos_err_m"], 3), "vel_err_ms": round(r["vel_err_ms"], 3),
        })

    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(rows, f, indent=2)

    print(f"\n{'config':32s} {'SR':>6s} {'drop':>6s} {'ok':>3s} {'lost/gain':>9s} "
          f"{'p':>7s} {'|e_p|':>6s} {'|e_v|':>6s}")
    for r in rows:
        print(f"{r['config']:32s} {r['SR_strict']:6.3f} {r['drop_pp']:5.1f}p "
              f"{'Y' if r['within_tol'] else 'n':>3s} {r['lost']:>4d}/{r['gained']:<4d} "
              f"{r['mcnemar_p']:7.4f} {r['pos_err_m']:6.3f} {r['vel_err_ms']:6.3f}")
    print(f"\nwritten to {args.out}/summary.csv")


if __name__ == "__main__":
    main()
