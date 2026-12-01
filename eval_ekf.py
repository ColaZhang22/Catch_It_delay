"""Phase 1: can the physics filter feed the frozen teacher well enough?

No vision yet. The per-frame measurement a perception model would produce is
simulated: the true ball centre, in the head camera's frame, plus Gaussian noise
(lateral sigma_xy, depth sigma_d), withheld whenever the ball is outside the
camera's field of view, optionally delayed and randomly dropped. BallEKF turns
the stream into the teacher's object state, which replaces the true one.

Config keys (comma separated, e.g. "meas=0.01,delay=2"):
    truth        privileged state, the paired baseline (always run)
    meas=<m>     lateral measurement std, per axis (default 0.01)
    depth=<m>    depth std (default: same as meas)
    delay=<k>    measurements are k control steps old
    comp=<0|1>   predict forward over the delay (default 1)
    drop=<p>     probability a measurement is lost
    prior=<0|1>  throw prior conditioned on the held position (default 1)
    drag=<0|1>   damping coefficient as a filter state (default 1)
    detect=<0|1> static phase + throw detection (default 1)

    python eval_ekf.py --sweep phase1 --episodes 300
    python eval_ekf.py --configs "meas=0.02,delay=2" --episodes 300

Besides success it records the error of the filtered state in the teacher's own
frame, binned by control steps since release, so the start-of-flight blind spot
can be seen directly.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import time

import mujoco
import numpy as np
import torch

import visual_common as vc
from cloud_ekf import BallEKF, to_teacher_frame
from eval_state_noise import mcnemar_exact
from eval_visual_policy import wilson
from gym_dcmm.utils.util import quat2theta

FPS = 25.0
RES = 224
MAX_BIN = 40

SWEEPS = {
    "phase1": [
        "truth",
        # 1-a measurement accuracy
        "meas=0.001", "meas=0.005", "meas=0.01", "meas=0.02", "meas=0.04",
        # 1-b depth alone gets worse
        "meas=0.005,depth=0.01", "meas=0.005,depth=0.02", "meas=0.005,depth=0.05",
        # 1-c delay, compensated, and one uncompensated
        "meas=0.01,delay=1", "meas=0.01,delay=2", "meas=0.01,delay=3",
        "meas=0.01,delay=2,comp=0",
        # 1-d lost measurements
        "meas=0.01,drop=0.1", "meas=0.01,drop=0.3",
        # 1-e ablations
        "meas=0.01,drag=0", "meas=0.01,prior=0", "meas=0.01,detect=0",
    ],
    "smoke": ["truth", "meas=0.001", "meas=0.01,delay=2"],
}

KEYS = {"meas": float, "depth": float, "delay": int, "comp": int, "drop": float,
        "prior": int, "drag": int, "detect": int}
DEFAULTS = {"meas": 0.01, "depth": None, "delay": 0, "comp": 1, "drop": 0.0,
            "prior": 1, "drag": 1, "detect": 1}


def parse_config(spec: str) -> dict:
    spec = spec.strip()
    if spec == "truth":
        return {"truth": True}
    cfg = dict(DEFAULTS)
    for item in spec.split(","):
        k, v = item.split("=")
        k = k.strip()
        if k not in KEYS:
            raise ValueError(f"unknown key {k!r} in {spec!r}")
        cfg[k] = KEYS[k](v)
    if cfg["depth"] is None:
        cfg["depth"] = cfg["meas"]
    cfg["truth"] = False
    return cfg


def config_name(cfg: dict) -> str:
    if cfg.get("truth"):
        return "truth"
    parts = [f"meas={cfg['meas']:g}"]
    if cfg["depth"] != cfg["meas"]:
        parts.append(f"depth={cfg['depth']:g}")
    for k in ("delay", "comp", "drop", "prior", "drag", "detect"):
        if cfg[k] != DEFAULTS[k]:
            parts.append(f"{k}={cfg[k]:g}")
    return ",".join(parts)


class Measurer:
    """Simulated perception: camera-frame Gaussian noise, FOV dropout, delay."""

    def __init__(self, cfg, n_env, seed):
        self.cfg = cfg
        self.rng = np.random.RandomState(seed)
        self.hist = [collections.deque(maxlen=cfg["delay"] + 1) for _ in range(n_env)]
        self.sig = np.array([cfg["meas"], cfg["meas"], cfg["depth"]])

    def reset(self, i):
        self.hist[i].clear()

    def push_and_read(self, i, inner):
        m, d = inner.Dcmm.model, inner.Dcmm.data
        cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "top")
        ball = d.body("object").xpos.copy()
        Rc = d.cam_xmat[cam].reshape(3, 3).copy()       # camera axes in world
        local = Rc.T @ (ball - d.cam_xpos[cam])
        depth = -local[2]
        visible = False
        if depth > 1e-6:
            f = (RES / 2.0) / math.tan(math.radians(m.cam_fovy[cam]) / 2.0)
            u = local[0] / depth * f + RES / 2.0
            v = -local[1] / depth * f + RES / 2.0
            visible = (0 <= u < RES) and (0 <= v < RES)
        hand = (d.body("link6").xpos.copy(), d.body("link6").xmat.reshape(3, 3).copy())
        self.hist[i].append((ball, Rc, visible, hand))
        if len(self.hist[i]) <= self.cfg["delay"]:
            return None, None, None
        ball, Rc, visible, hand = self.hist[i][0]
        if not visible or self.rng.rand() < self.cfg["drop"]:
            return None, None, hand
        # camera frame: x right, y up, depth along -z
        noise_cam = self.rng.normal(size=3) * self.sig
        z = ball + Rc @ noise_cam
        R = Rc @ np.diag(np.maximum(self.sig, 1e-3) ** 2) @ Rc.T
        return z, R, hand


def robot_pose(inner):
    d = inner.Dcmm.data
    q = d.body("base_link").xquat
    return d.body("arm_base").xpos.copy(), float(quat2theta(q[0], q[3]))


@torch.no_grad()
def run_config(env, teacher, track_norm, hand_norm, cfg, args, device):
    n_env = len(env.envs)
    quota = math.ceil(args.episodes / n_env)
    seeds = list(range(n_env * (quota + 4)))
    for i, e in enumerate(env.envs):
        e.unwrapped.episode_seed_queue = seeds[i::n_env]
    np.random.seed(args.seed)
    obs, _ = env.reset()

    truth = cfg.get("truth", False)
    if not truth:
        meas = Measurer(cfg, n_env, args.noise_seed)
        ekfs = [BallEKF(drag=bool(cfg["drag"]), informed_prior=bool(cfg["prior"]),
                        detect_throw=bool(cfg["detect"])) for _ in range(n_env)]
        ahead = cfg["delay"] if cfg["comp"] else 0
    prev_pose = [robot_pose(e.unwrapped) for e in env.envs]
    first = np.ones(n_env, dtype=bool)
    since = np.full(n_env, -1)                      # control steps since release
    done_count = np.zeros(n_env, dtype=int)
    touched = np.zeros(n_env, dtype=bool)
    outcomes = {}
    # error accumulators: bins -1 (held) .. MAX_BIN, split pre/post contact
    err = {k: np.zeros((2, MAX_BIN + 2)) for k in ("pos", "vel", "n")}
    vel_dot = np.zeros(2)                           # for a velocity scale-bias estimate

    while (done_count < quota).any():
        state = vc.raw_state(obs).copy()
        cur_seed = [e.unwrapped.episode_seed for e in env.envs]
        for i, e in enumerate(env.envs):
            inner = e.unwrapped
            if inner.object_throw:
                since[i] += 1
            pose = robot_pose(inner)
            if not truth:
                z, R, hand = meas.push_and_read(i, inner)
                ekfs[i].step(z, R, hand)
                d = inner.Dcmm.data
                hand_now = (d.body("link6").xpos.copy(), d.body("link6").xmat.reshape(3, 3).copy())
                p_now, p_prev = ekfs[i].output(ahead, hand_now)
                rel = to_teacher_frame(p_now, *pose)
                rel_prev = to_teacher_frame(p_prev, *prev_pose[i])
                vel = np.zeros(3) if first[i] else (rel - rel_prev) * FPS
                if done_count[i] < quota:
                    b = min(since[i], MAX_BIN) + 1
                    c = int(touched[i])
                    err["pos"][c, b] += np.linalg.norm(rel - state[i, 12:15])
                    err["vel"][c, b] += np.linalg.norm(vel - state[i, 15:18])
                    err["n"][c, b] += 1
                    if since[i] >= 0 and not touched[i]:
                        vt = state[i, 15:18]
                        vel_dot += (vel @ vt, vt @ vt)
                state[i, 12:15] = rel
                state[i, 15:18] = vel
            prev_pose[i] = pose
            first[i] = False

        norm = vc.normalize(torch.from_numpy(state).to(device), track_norm, hand_norm)
        action = vc.policy_mu(teacher, norm)
        # step_touch survives the auto-reset, so a new episode would start out
        # "touched"; only count it once the object has been released
        touched |= np.array([e.unwrapped.step_touch and e.unwrapped.object_throw
                             for e in env.envs])
        obs, _, terminated, truncated, _ = env.step(vc.action_to_dict(action))
        done = np.logical_or(terminated, truncated)
        # gymnasium 0.29 auto-resets inside step(): obs/data already belong to
        # the next episode, so the seed was read before stepping
        for i in np.flatnonzero(done):
            if done_count[i] < quota:
                outcomes[cur_seed[i]] = (bool(touched[i] and truncated[i]),
                                         bool(truncated[i]))
                done_count[i] += 1
            touched[i] = False
            since[i] = -1
            first[i] = True
            prev_pose[i] = robot_pose(env.envs[i].unwrapped)
            if not truth:
                ekfs[i].reset()
                meas.reset(i)

    errors = None
    if not truth:
        n = err["n"]
        tot = n.sum()
        pre = n[0, 1:].sum()
        errors = {
            "pos_err_m": float(err["pos"].sum() / tot),
            "vel_err_ms": float(err["vel"].sum() / tot),
            "flight_precontact_pos_err_m": float(err["pos"][0, 1:].sum() / max(pre, 1)),
            "flight_precontact_vel_err_ms": float(err["vel"][0, 1:].sum() / max(pre, 1)),
            "held_pos_err_m": float(err["pos"][0, 0] / max(n[0, 0], 1)),
            "vel_scale": float(vel_dot[0] / max(vel_dot[1], 1e-9)),
            "curve_since_release": {
                "steps": list(range(-1, MAX_BIN + 1)),
                "pos_precontact": (err["pos"][0] / np.maximum(n[0], 1)).round(4).tolist(),
                "vel_precontact": (err["vel"][0] / np.maximum(n[0], 1)).round(4).tolist(),
                "n_precontact": n[0].astype(int).tolist(),
                "pos_postcontact": (err["pos"][1] / np.maximum(n[1], 1)).round(4).tolist(),
                "vel_postcontact": (err["vel"][1] / np.maximum(n[1], 1)).round(4).tolist(),
                "n_postcontact": n[1].astype(int).tolist(),
            },
        }
    return outcomes, errors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sweep", choices=sorted(SWEEPS), default=None)
    p.add_argument("--configs", nargs="*", default=None)
    p.add_argument("--checkpoint", default="assets/models/catch_two_stage.pth")
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--env-time", type=float, default=2.5)
    p.add_argument("--construct-seed", type=int, default=4242)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--noise-seed", type=int, default=0)
    p.add_argument("--tolerance", type=float, default=0.05)
    p.add_argument("--out", default="outputs/ekf_phase1")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    specs = (list(SWEEPS[args.sweep]) if args.sweep else []) + (args.configs or [])
    if not specs:
        p.error("give --sweep or --configs")
    cfgs, seen = [parse_config("truth")], {"truth"}
    for s in specs:
        c = parse_config(s)
        if config_name(c) not in seen:
            seen.add(config_name(c))
            cfgs.append(c)

    os.makedirs(os.path.join(args.out, "configs"), exist_ok=True)
    device = torch.device(args.device)
    teacher, track_norm, hand_norm = vc.build_teacher(args.checkpoint, device)
    np.random.seed(args.construct_seed)
    env = vc.make_image_env(args.num_envs, RES, args.env_time)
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
        outcomes, errors = run_config(env, teacher, track_norm, hand_norm, cfg, args, device)
        n = len(outcomes)
        strict = sum(o[0] for o in outcomes.values())
        ps, lo, hi = wilson(strict, n)
        r = {"name": name, "config": cfg, "episodes": n,
             "success_strict": ps, "success_strict_ci": [lo, hi],
             "success_loose": sum(o[1] for o in outcomes.values()) / n,
             **(errors or {}), "seconds": time.time() - t0,
             "per_episode": {str(k): v[0] for k, v in sorted(outcomes.items())}}
        with open(path, "w") as f:
            json.dump(r, f, indent=1)
        results.append(r)
        extra = ""
        if errors:
            extra = (f"  flight |e_p| {errors['flight_precontact_pos_err_m']:.3f} m"
                     f"  |e_v| {errors['flight_precontact_vel_err_ms']:.3f} m/s"
                     f"  vscale {errors['vel_scale']:.3f}")
        print(f"{name:34s} SR {ps:.3f} [{lo:.3f},{hi:.3f}]{extra}  ({r['seconds']:.0f}s)",
              flush=True)
    env.close()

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
            "drop_pp": round(100 * drop, 1), "within_tol": drop <= args.tolerance,
            "lost": lost, "gained": gained, "mcnemar_p": round(pval, 4),
            "flight_pos_err_m": round(r.get("flight_precontact_pos_err_m", 0.0), 4),
            "flight_vel_err_ms": round(r.get("flight_precontact_vel_err_ms", 0.0), 4),
            "all_pos_err_m": round(r.get("pos_err_m", 0.0), 4),
            "all_vel_err_ms": round(r.get("vel_err_ms", 0.0), 4),
            "vel_scale": round(r.get("vel_scale", 1.0), 4),
        })
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{'config':34s} {'SR':>6s} {'drop':>6s} ok {'lost/gain':>9s} {'p':>7s} "
          f"{'fl|e_p|':>7s} {'fl|e_v|':>7s} {'vscale':>6s}")
    for r in rows:
        print(f"{r['config']:34s} {r['SR_strict']:6.3f} {r['drop_pp']:5.1f}p "
              f"{'Y' if r['within_tol'] else 'n':>2s} {r['lost']:>4d}/{r['gained']:<4d} "
              f"{r['mcnemar_p']:7.4f} {r['flight_pos_err_m']:7.4f} "
              f"{r['flight_vel_err_ms']:7.4f} {r['vel_scale']:6.3f}")
    print(f"\nwritten to {args.out}/summary.csv")


if __name__ == "__main__":
    main()
