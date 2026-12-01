"""Phases 3-5: the whole edge -> cloud pipeline in closed loop.

Per control step and per robot:

  edge   render RGB-D (224x224) -> 56x56 thumbnail -> EdgeSelector softmax
         -> choose K patches (fixed top-k, or adaptive: smallest set holding
         tau of the mass; K = 0 when the selector says "absent")
  uplink K x (16x16 RGB + 16x16 uint16 depth + 1 B index) = K x 1281 B
  cloud  MeasureNet -> (u, v, z, sigma, found) -> camera frame -> world
         -> BallEKF (p, v, k, g) -> teacher frame -> frozen teacher -> action
  down   action + where the object will be next frame (EKF prediction
         projected into the camera), the selector's prior channel

Configs (each on the same fixed episode set as eval_ekf.py, paired with truth):
    truth             privileged object state (the reference)
    oracle            the patches that truly hold object pixels (selector ceiling)
    full              all 196 patches (no compression)
    top<k>            selector, fixed budget k
    tau<t>            selector, adaptive budget at mass tau
    rand<k>           k uniformly random patches (selector floor)
    ..._noprior       selector without the downlinked prior
    ..._d<k>          uplink delay of k control steps (k x 40 ms): the packet
                      captured at t (patches, camera pose, wrist pose) reaches
                      the cloud EKF at t + k. Proprioception stays current.
                      The selector prior would need a downlink, so _d<k> on
                      the image pipeline requires _noprior.
    ..._d<k>_nocomp   the EKF estimate is used as is, k steps stale (default:
                      predicted k steps forward with the ballistic model)
    truth_d<k>        the true object position k steps old, no prediction
    ..._c<C>          uplink of capacity C Mb/s, where the delay follows from the
                      payload: a frame of B bytes occupies the link for 8B/C s
                      and is usable from the first control step that starts
                      after its last bit arrived, d = ceil(8B / (C*40 ms)) >= 1.
                      One frame on the link at a time; a frame captured while
                      the link is busy is skipped (latest-frame-only, as live
                      video does). The EKF advances to each packet's capture
                      step when it arrives (prediction only for skipped frames)
                      and outputs the prediction to the current step. Needs
                      _noprior on selector configs.
    ..._fit_c<C>      as _c<C>, adaptive budget capped at the largest K whose
                      frame fits one control period at C (at least 1)

    python eval_pipeline.py --configs truth oracle full tau0.95 top1 top2 top4 \
        --episodes 300
    python eval_pipeline.py --configs tau0.95_noprior_d2 tau0.95_noprior_d2_nocomp \
        truth_d2 --summary summary_delay.csv

Writes per-config JSON (success, paired outcomes, bytes, errors) and a per-step
npz log used by tools/plot_pipeline.py for the softmax / entropy analysis.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import re
import time

import mujoco
import numpy as np
import torch

import visual_common as vc
from cloud_ekf import DT, BallEKF, _jacobian, propagate, to_teacher_frame
from eval_ekf import FPS, robot_pose
from eval_state_noise import mcnemar_exact
from eval_visual_policy import wilson
from gen_placement_data import FrameRenderer
from gym_dcmm.algs.ppo_dcmm.models_measure import (
    FOCAL, LOW, P, RES, SIDE, EdgeSelector, MeasureNet, choose_patches, entropy,
    low_input, patch_input, prior_map, uvz_to_camera)

PATCH_BYTES = P * P * 3 + P * P * 2 + 1        # RGB + uint16 depth + index
STATE_BYTES = 24 * 4 + 3 * 4                   # proprioception + odometry


def parse(name):
    c = {"name": name, "delay": 0, "comp": True, "cap": None, "fit": False, "rep": 1}
    base = name
    m = re.search(r"_r(\d+)$", base)
    if m:
        # replicate: the same computation in a new process, cached under its
        # own name (GPU inference is not bit-exact between runs, so replicates
        # measure the run-to-run spread)
        c["rep"], base = int(m.group(1)), base[:m.start()]
    if base.endswith("_nocomp"):
        c["comp"], base = False, base[:-len("_nocomp")]
    m = re.search(r"_c(\d+(?:\.\d+)?)$", base)
    if m:
        c["cap"], base = float(m.group(1)), base[:m.start()]
    m = re.search(r"_d(\d+)$", base)
    if m:
        c["delay"], base = int(m.group(1)), base[:m.start()]
    if base.endswith("_fit"):
        c["fit"], base = True, base[:-len("_fit")]
    if c["cap"] is not None and c["delay"]:
        raise ValueError(f"{name}: _c<C> sets the delay from the payload; drop _d<k>")
    if c["fit"] and c["cap"] is None:
        raise ValueError(f"{name}: _fit needs a link capacity _c<C>")
    c["truth"] = base == "truth"
    if c["truth"] and c["cap"] is not None:
        raise ValueError(f"{name}: no link model for the true state")
    c["prior"] = not base.endswith("_noprior")
    base = base.replace("_noprior", "")
    if base in ("truth", "oracle", "full"):
        c["mode"] = base
    elif base.startswith("tau"):
        c["mode"], c["tau"] = "tau", float(base[3:])
    elif base.startswith("top"):
        c["mode"], c["k"] = "top", int(base[3:])
    elif base.startswith("rand"):
        c["mode"], c["k"] = "rand", int(base[4:])
    else:
        raise ValueError(name)
    if (c["delay"] or c["cap"] is not None) and c["prior"] and c["mode"] in ("tau", "top"):
        raise ValueError(f"{name}: the selector prior is the cloud EKF's prediction, "
                         "which needs a downlink; use ..._noprior_d<k> / _noprior_c<C>")
    if c["fit"] and c["mode"] != "tau":
        raise ValueError(f"{name}: _fit caps the adaptive budget only")
    return c


def predict_prior(ekf, cam_pos, Rc, hand):
    """Where the object will be in the next frame, as (u, v, sigma_px)."""
    if ekf.mode == "flight":
        x = propagate(ekf.x, DT)
        J = _jacobian(ekf.x, DT)
        Pp = (J @ ekf.P @ J.T)[:3, :3]
        p, extra = x[:3], 0.0
    elif ekf.mode == "static":
        # a throw can start any frame: 2.5 m/s x 40 ms of slack around the hold
        p, Pp, extra = ekf.x[:3], ekf.P[:3, :3], 0.12
    elif ekf.mode == "attached" and hand is not None:
        p, Pp, extra = hand[0] + hand[1] @ ekf.offset, np.eye(3) * 0.03 ** 2, 0.0
    else:
        return None
    local = Rc.T @ (p - cam_pos)
    z = -local[2]
    if z < 0.1:
        return None
    u = local[0] / z * FOCAL + RES / 2
    v = -local[1] / z * FOCAL + RES / 2
    s = math.sqrt(max(np.linalg.eigvalsh(Pp).max(), 0.0)) + extra
    return u, v, float(np.clip(FOCAL * s / z + 4.0, 4.0, 60.0))


@torch.no_grad()
def run_config(env, rnds, teacher, tn, hn, mnet, snet, calib, cfg, args, dev):
    n_env = len(env.envs)
    quota = math.ceil(args.episodes / n_env)
    seeds = list(range(args.seed_offset, args.seed_offset + n_env * (quota + 4)))
    for i, e in enumerate(env.envs):
        e.unwrapped.episode_seed_queue = seeds[i::n_env]
    np.random.seed(args.seed)
    obs, _ = env.reset()
    rng = np.random.RandomState(args.noise_seed)
    truth = cfg["truth"]
    gp = None
    if args.grasp_prior and os.path.exists(args.grasp_prior):
        g = json.load(open(args.grasp_prior))
        gp = (np.array(g["mean"]), np.array(g["cov"]))
    link = cfg["cap"] is not None
    ekfs = [BallEKF(robust_attach=bool(args.robust_attach), grasp_prior=gp,
                    gap_window=link) for _ in range(n_env)]
    # uplink queue: what was captured `delay` steps ago is what arrives now
    delay = cfg["delay"]
    ahead = delay if cfg["comp"] else 0
    uplink = [collections.deque(maxlen=delay + 1) for _ in range(n_env)]
    stale = [collections.deque(maxlen=delay + 2) for _ in range(n_env)]   # truth_d<k>
    # capacity-limited uplink (_c<C>): times in control steps since episode start
    k_max = args.k_max
    if link:
        bps = cfg["cap"] * 1e6
        if cfg["fit"]:
            k_max = min(k_max, max(1, int((bps * DT / 8 - STATE_BYTES) // PATCH_BYTES)))
        link_free = np.zeros(n_env)                     # link idle from this time on
        arrive = np.zeros(n_env, int)
        inflight = [collections.deque() for _ in range(n_env)]   # (capture, arrival, pkt)
        filt_t = np.full(n_env, -1)                     # capture step the EKF is at
        hand_hist = [dict() for _ in range(n_env)]      # wrist pose per step (proprio)
    prior = [None] * n_env
    prev_pose = [robot_pose(e.unwrapped) for e in env.envs]
    first = np.ones(n_env, bool)
    since = np.full(n_env, -1)
    step_in_ep = np.zeros(n_env, int)
    done_count = np.zeros(n_env, int)
    touched = np.zeros(n_env, bool)
    outcomes, log = {}, []
    cams = [mujoco.mj_name2id(e.unwrapped.Dcmm.model, mujoco.mjtObj.mjOBJ_CAMERA, "top")
            for e in env.envs]
    t_net = 0.0
    dump = [] if (args.dump_seed >= 0 and cfg["name"] == args.dump_config) else None
    dump_w_meas = {}

    while (done_count < quota).any():
        state = vc.raw_state(obs).copy()
        cur_seed = [e.unwrapped.episode_seed for e in env.envs]
        datas = [e.unwrapped.Dcmm.data for e in env.envs]
        for i, e in enumerate(env.envs):
            if e.unwrapped.object_throw:
                since[i] += 1
        if not truth:
            fr = [rnds[i].render(datas[i]) for i in range(n_env)]
            rgb = np.stack([f[0] for f in fr])
            dmm = np.stack([np.clip(np.nan_to_num(f[1]) * 1000, 0, 65535).astype(np.uint16)
                            for f in fr])
            mask = np.stack([f[2] for f in fr])
            counts = mask.reshape(n_env, SIDE, P, SIDE, P).sum((2, 4)).reshape(n_env, -1)
            ntot = counts.sum(1)
            # ground truth for logging: object centre in each camera
            gt = []
            for i, d in enumerate(datas):
                ball = d.body("object").xpos.copy()
                Rc = d.cam_xmat[cams[i]].reshape(3, 3).copy()
                loc = Rc.T @ (ball - d.cam_xpos[cams[i]])
                z = -loc[2]
                u = loc[0] / z * FOCAL + RES / 2 if z > 1e-6 else -1
                v = -loc[1] / z * FOCAL + RES / 2 if z > 1e-6 else -1
                gt.append((ball, Rc, d.cam_xpos[cams[i]].copy(), u, v, z,
                           z > 1e-6 and 0 <= u < RES and 0 <= v < RES))

            # ---------------- edge: choose patches ----------------
            t0 = time.time()
            H_sel = np.full(n_env, np.nan)
            p_abs = np.full(n_env, np.nan)
            w_np = None
            mode = cfg["mode"]
            if mode in ("tau", "top"):
                lr = torch.from_numpy(rgb.reshape(n_env, LOW, 4, LOW, 4, 3).mean((2, 4))
                                      .astype(np.uint8)).to(dev)
                ld = torch.from_numpy(dmm.reshape(n_env, LOW, 4, LOW, 4).min((2, 4))
                                      .astype(np.int32)).to(dev)
                on = np.array([cfg["prior"] and prior[i] is not None for i in range(n_env)])
                puv = np.array([prior[i][:2] if on[i] else (0.0, 0.0) for i in range(n_env)])
                psg = np.array([prior[i][2] if on[i] else 10.0 for i in range(n_env)])
                pm = prior_map(torch.tensor(puv, dtype=torch.float32, device=dev),
                               torch.tensor(psg, dtype=torch.float32, device=dev),
                               torch.tensor(on, dtype=torch.float32, device=dev))
                logits = snet(low_input(lr, ld, pm))
                sel, w, H, pa = choose_patches(logits, mode, k=cfg.get("k", 4),
                                               tau=cfg.get("tau", 0.95), k_max=k_max)
                sel = [s.cpu().numpy() for s in sel]
                H_sel, p_abs = H.cpu().numpy(), pa.cpu().numpy()
                w_np = w.float().cpu().numpy()
            elif mode == "oracle":
                sel = [np.flatnonzero(counts[i] > 0) for i in range(n_env)]
            elif mode == "full":
                sel = [np.arange(SIDE * SIDE) for _ in range(n_env)]
            else:
                sel = [rng.choice(SIDE * SIDE, cfg["k"], replace=False) for _ in range(n_env)]
            # ---------------- uplink: capacity-limited link ----------------
            sent = np.ones(n_env, bool)
            if link:
                for i in range(n_env):
                    if step_in_ep[i] + 1e-9 < link_free[i]:
                        sent[i] = False                  # link busy: frame skipped
                        sel[i] = sel[i][:0]
                    else:
                        n_bytes = PATCH_BYTES * len(sel[i]) + STATE_BYTES
                        busy = 8.0 * n_bytes / bps / DT  # serialization, in steps
                        link_free[i] = step_in_ep[i] + busy
                        arrive[i] = step_in_ep[i] + max(1, math.ceil(busy - 1e-9))
            Ks = np.array([len(s) for s in sel])
            cover = np.array([counts[i, sel[i]].sum() / max(ntot[i], 1) for i in range(n_env)])

            # ---------------- cloud: measure ----------------
            meas = [None] * n_env
            todo = np.flatnonzero(Ks > 0)
            if len(todo):
                kmax = int(Ks[todo].max())
                idx = np.zeros((len(todo), kmax), np.int64)
                valid = np.zeros((len(todo), kmax), bool)
                for j, i in enumerate(todo):
                    idx[j, :Ks[i]] = sel[i]
                    valid[j, :Ks[i]] = True
                tr_ = torch.from_numpy(rgb[todo]).to(dev).reshape(len(todo), SIDE, P, SIDE, P, 3)
                tr_ = tr_.permute(0, 1, 3, 2, 4, 5).reshape(len(todo), SIDE * SIDE, P, P, 3)
                td = torch.from_numpy(dmm[todo].astype(np.int32)).to(dev).reshape(
                    len(todo), SIDE, P, SIDE, P).permute(0, 1, 3, 2, 4).reshape(
                    len(todo), SIDE * SIDE, P, P)
                it = torch.from_numpy(idx).to(dev)
                g4 = it[:, :, None, None, None].expand(-1, -1, P, P, 3)
                pix, zz = patch_input(torch.gather(tr_, 1, g4),
                                      torch.gather(td, 1, it[:, :, None, None].expand(-1, -1, P, P)))
                vt = torch.from_numpy(valid).to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = mnet(pix, zz, it, vt)
                uv = out["uv"].float().cpu().numpy()
                zc = out["z"].float().cpu().numpy()
                su = out["log_sig_uv"].exp().float().cpu().numpy() * calib[0]
                sz = out["log_sig_z"].exp().float().cpu().numpy() * calib[1]
                fp = torch.sigmoid(out["found_logit"]).float().cpu().numpy()
                Hm = out["entropy"].float().cpu().numpy()
                wm = out["w"].float().cpu().numpy()
                for j, i in enumerate(todo):
                    meas[i] = (uv[j], zc[j], su[j], sz[j], fp[j], Hm[j])
                    if dump is not None and cur_seed[i] == args.dump_seed and done_count[i] < quota:
                        wd = np.zeros(SIDE * SIDE, np.float32)
                        wd[sel[i]] = wm[j, :Ks[i]]
                        dump_w_meas[step_in_ep[i]] = wd
            if dump is not None:
                for i in range(n_env):
                    if cur_seed[i] == args.dump_seed and done_count[i] < quota:
                        dump.append({"rgb": rgb[i], "counts": counts[i].astype(np.int32),
                                     "sel": np.isin(np.arange(SIDE * SIDE), sel[i]),
                                     "w_sel": w_np[i] if w_np is not None else np.zeros(SIDE * SIDE),
                                     "step": step_in_ep[i], "since": since[i],
                                     "H_sel": H_sel[i], "K": Ks[i],
                                     "prior": prior[i] if prior[i] is not None else (np.nan,) * 3})
            t_net += time.time() - t0

        # ---------------- cloud: filter + teacher ----------------
        for i, e in enumerate(env.envs):
            inner = e.unwrapped
            pose = robot_pose(inner)
            if not truth:
                d = datas[i]
                hand = (d.body("link6").xpos.copy(), d.body("link6").xmat.reshape(3, 3).copy())
                ball, Rc, cpos, gu, gv, gz, gvis = gt[i]
                zw = R = None
                m = meas[i]
                rec_m = (np.nan,) * 7
                if m is not None:
                    uv_, z_, su_, sz_, fp_, Hm_ = m
                    pc = uvz_to_camera(torch.tensor(uv_), torch.tensor(z_)).numpy()
                    pw = cpos + Rc @ pc
                    e_uv = math.hypot(uv_[0] - gu, uv_[1] - gv) if gvis else np.nan
                    rec_m = (fp_, Hm_, e_uv, z_ - gz, float(np.linalg.norm(pw - ball)), su_, sz_)
                    if fp_ > 0.5 and np.isfinite(pw).all() and z_ > 0.1:
                        sl = max(z_ * su_ / FOCAL, 1e-3)
                        zw = pw
                        R = Rc @ np.diag([sl ** 2, sl ** 2, max(sz_, 2e-3) ** 2]) @ Rc.T
                pkt = (zw, R, hand)
                if link:
                    s_ = int(step_in_ep[i])
                    hand_hist[i][s_] = hand
                    if s_ == 0:
                        # the stream ran before the episode began and the object
                        # sat still in the thrower's hand: the last frame the
                        # server got before t=0 shows it where it is now
                        ekfs[i].step(*pkt)
                        filt_t[i] = -1
                    if sent[i]:
                        inflight[i].append((s_, int(arrive[i]), pkt))
                    while inflight[i] and inflight[i][0][1] <= s_:
                        c_, _, pk = inflight[i].popleft()
                        for cc in range(int(filt_t[i]) + 1, c_):
                            ekfs[i].step(None, None, hand_hist[i][cc])   # skipped frame
                        ekfs[i].step(*pk)            # capture-time wrist for attach
                        filt_t[i] = c_
                    age = s_ - int(filt_t[i])
                    p_now, p_prev = ekfs[i].output(age if cfg["comp"] else 0, hand)
                else:
                    if not uplink[i]:
                        # the camera ran before the episode began and the object sat
                        # still in the thrower's hand, so what is already on the link
                        # at t=0 shows it where it is now (same as truth_d<k>);
                        # starting empty would hand the teacher the EKF's zero state
                        uplink[i].extend([pkt] * delay)
                    uplink[i].append(pkt)
                    ekfs[i].step(*uplink[i][0])          # capture-time wrist for attach
                    age = delay
                    p_now, p_prev = ekfs[i].output(ahead, hand)
                rel = to_teacher_frame(p_now, *pose)
                rel_prev = to_teacher_frame(p_prev, *prev_pose[i])
                vel = np.zeros(3) if first[i] else (rel - rel_prev) * FPS
                if done_count[i] < quota:
                    pe = prior[i]
                    log.append((cur_seed[i], step_in_ep[i], since[i], gvis, ntot[i], Ks[i],
                                H_sel[i], p_abs[i], cover[i], *rec_m,
                                {"empty": 0, "static": 1, "flight": 2, "attached": 3}[ekfs[i].mode],
                                float(np.linalg.norm(rel - state[i, 12:15])),
                                float(np.linalg.norm(vel - state[i, 15:18])),
                                touched[i], pe is not None,
                                math.hypot(pe[0] - gu, pe[1] - gv) if (pe is not None and gvis) else np.nan,
                                pe[2] if pe is not None else np.nan,
                                float(sent[i]), age))
                state[i, 12:15] = rel
                state[i, 15:18] = vel
                prior[i] = predict_prior(ekfs[i], cpos, Rc, hand)
            elif delay:
                # perfect perception, `delay` steps old, no prediction
                stale[i].append(datas[i].body("object").xpos.copy())
                n_ = len(stale[i])
                rel = to_teacher_frame(stale[i][max(n_ - 1 - delay, 0)], *pose)
                rel_prev = to_teacher_frame(stale[i][max(n_ - 2 - delay, 0)], *prev_pose[i])
                state[i, 12:15] = rel
                state[i, 15:18] = np.zeros(3) if first[i] else (rel - rel_prev) * FPS
            prev_pose[i] = pose
            first[i] = False
            step_in_ep[i] += 1

        norm = vc.normalize(torch.from_numpy(state).to(dev), tn, hn)
        action = vc.policy_mu(teacher, norm)
        touched |= np.array([e.unwrapped.step_touch and e.unwrapped.object_throw
                             for e in env.envs])
        obs, _, terminated, truncated, _ = env.step(vc.action_to_dict(action))
        done = np.logical_or(terminated, truncated)
        for i in np.flatnonzero(done):
            if done_count[i] < quota:
                outcomes[cur_seed[i]] = (bool(touched[i] and truncated[i]), bool(truncated[i]))
                done_count[i] += 1
            touched[i] = False
            since[i] = -1
            first[i] = True
            step_in_ep[i] = 0
            prev_pose[i] = robot_pose(env.envs[i].unwrapped)
            ekfs[i].reset()
            uplink[i].clear()
            stale[i].clear()
            prior[i] = None
            if link:
                link_free[i] = 0.0
                inflight[i].clear()
                filt_t[i] = -1
                hand_hist[i].clear()
    if dump:
        keys = [k for k in dump[0] if k != "prior"]
        np.savez_compressed(os.path.join(args.out, f"episode{args.dump_seed}_{cfg['name']}.npz"),
                            **{k: np.stack([np.asarray(d[k]) for d in dump]) for k in keys},
                            prior=np.array([d["prior"] for d in dump], dtype=np.float64),
                            w_meas=np.stack([dump_w_meas.get(int(d["step"]),
                                                             np.zeros(SIDE * SIDE, np.float32))
                                             for d in dump]))
    cols = ["seed", "step", "since", "visible", "n_pix", "K", "H_sel", "p_abs", "cover",
            "found_p", "H_meas", "e_uv", "e_z", "e_3d", "sig_uv", "sig_z", "mode", "e_pos", "e_vel",
            "touched", "prior_on", "prior_err", "prior_sig", "sent", "age"]
    arr = {c: np.array([r[j] for r in log], dtype=np.float64) for j, c in enumerate(cols)} \
        if log else {}
    return outcomes, arr, t_net


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="+", required=True)
    p.add_argument("--measurer", default="outputs/measurer/best.pth")
    p.add_argument("--selector", default="outputs/selector/best.pth")
    p.add_argument("--checkpoint", default="assets/models/catch_two_stage.pth")
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--construct-seed", type=int, default=4242)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--noise-seed", type=int, default=0)
    p.add_argument("--k-max", type=int, default=16)
    p.add_argument("--out", default="outputs/pipeline_eval")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--summary", default="summary.csv",
                   help="paired table of this invocation's configs vs truth")
    p.add_argument("--dump-seed", type=int, default=-1,
                   help="save every frame of this episode (for the glow figure)")
    p.add_argument("--dump-config", default="tau0.95")
    p.add_argument("--robust-attach", type=int, default=1,
                   help="cloud EKF trusts the hand once the object is caught")
    p.add_argument("--grasp-prior", default="outputs/grasp_prior.json")
    p.add_argument("--seed-offset", type=int, default=0,
                   help="first episode seed; 0..299 was used for development, "
                        "the reported test set starts at 100000")
    args = p.parse_args()
    dev = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.4)
    os.makedirs(os.path.join(args.out, "configs"), exist_ok=True)

    teacher, tn, hn = vc.build_teacher(args.checkpoint, dev)
    ck = torch.load(args.measurer, map_location=dev, weights_only=False)
    mnet = MeasureNet(dim=ck["args"]["dim"], depth=ck["args"]["depth"]).to(dev).eval()
    mnet.load_state_dict(ck["model"])
    # rescale predicted sigmas so normalised errors have unit RMS on validation
    calib = (ck["val"]["full/calib_uv"], ck["val"]["full/calib_z"])
    snet = EdgeSelector().to(dev).eval()
    if os.path.exists(args.selector):
        snet.load_state_dict(torch.load(args.selector, map_location=dev,
                                        weights_only=False)["model"])
    np.random.seed(args.construct_seed)
    env = vc.make_image_env(args.num_envs, RES, 2.5)
    rnds = [FrameRenderer(e.unwrapped.Dcmm.model) for e in env.envs]
    vc.release_heap()
    print(f"sigma calibration x{calib[0]:.2f} (uv) x{calib[1]:.2f} (z)", flush=True)

    names = list(dict.fromkeys(["truth"] + args.configs))
    results = []
    for name in names:
        cfg = parse(name)
        path = os.path.join(args.out, "configs", f"{name}.json")
        if os.path.exists(path) and not args.overwrite:
            results.append(json.load(open(path)))
            print(f"[cached] {name}", flush=True)
            continue
        t0 = time.time()
        outcomes, arr, t_net = run_config(env, rnds, teacher, tn, hn, mnet, snet, calib,
                                          cfg, args, dev)
        n = len(outcomes)
        k = sum(o[0] for o in outcomes.values())
        ps, lo, hi = wilson(k, n)
        r = {"name": name, "config": cfg, "episodes": n, "success_strict": ps,
             "ci": [lo, hi], "success_loose": sum(o[1] for o in outcomes.values()) / n,
             "seconds": time.time() - t0,
             "per_episode": {str(s): v[0] for s, v in sorted(outcomes.items())}}
        if arr:
            np.savez_compressed(os.path.join(args.out, "configs", f"{name}_steps.npz"), **arr)
            K = arr["K"]
            fl = (arr["since"] >= 0) & (arr["touched"] < 0.5)
            vis = arr["visible"] > 0.5
            snt = arr["sent"] > 0.5
            ok = np.isfinite(arr["e_3d"]) & vis & (arr["found_p"] > 0.5)
            up = snt * (K * PATCH_BYTES + STATE_BYTES)          # bytes put on the link
            r.update({
                "K_mean": float(K.mean()), "K_mean_visible": float(K[vis].mean()),
                "K_mean_flight": float(K[fl].mean()),
                "K_mean_sent": float(K[snt].mean()),
                "bytes_image": float(K.mean() * PATCH_BYTES),
                "bytes_total": float(K.mean() * PATCH_BYTES + STATE_BYTES),
                "sent_frac": float(snt.mean()),
                "uplink_mbps": float(up.mean() * 8 / DT / 1e6),
                "age_mean": float(arr["age"].mean()),
                "age_mean_flight": float(arr["age"][fl].mean()),
                "cover_visible": float(arr["cover"][vis & (arr["n_pix"] >= 2) & snt].mean()),
                "meas_e3d_mm_med_flight": float(np.nanmedian(arr["e_3d"][ok & fl]) * 1000),
                "ekf_pos_err_flight": float(np.mean(arr["e_pos"][fl])),
                "ekf_vel_err_flight": float(np.mean(arr["e_vel"][fl])),
                "net_ms_per_step": 1000 * t_net / max(len(K) / args.num_envs, 1),
            })
        with open(path, "w") as f:
            json.dump(r, f, indent=1)
        results.append(r)
        extra = ""
        if "K_mean" in r:
            extra = (f"  K {r['K_mean']:.2f} ({r['bytes_image']:.0f} B)  cover "
                     f"{r['cover_visible']:.3f}  meas {r['meas_e3d_mm_med_flight']:.1f} mm  "
                     f"ekf {r['ekf_pos_err_flight']*100:.1f} cm / {r['ekf_vel_err_flight']:.3f} m/s"
                     f"  sent {r['sent_frac']:.3f}  age(flight) {r['age_mean_flight']:.2f}"
                     f"  {r['uplink_mbps']:.3f} Mb/s")
        print(f"{name:18s} SR {ps:.3f} [{lo:.3f},{hi:.3f}]{extra}  ({r['seconds']:.0f}s)",
              flush=True)
    env.close()

    base = results[0]
    rows = []
    for r in results:
        common = sorted(set(base["per_episode"]) & set(r["per_episode"]), key=int)
        a = np.array([base["per_episode"][s] for s in common])
        b = np.array([r["per_episode"][s] for s in common])
        lost, gained, pval = mcnemar_exact(a, b)
        rows.append({"config": r["name"], "SR": round(r["success_strict"], 3),
                     "CI_lo": round(r["ci"][0], 3), "CI_hi": round(r["ci"][1], 3),
                     "drop_pp": round(100 * (base["success_strict"] - r["success_strict"]), 1),
                     "lost": lost, "gained": gained, "mcnemar_p": round(pval, 4),
                     "K_mean": round(r.get("K_mean", 0), 2),
                     "bytes_image": round(r.get("bytes_image", 0)),
                     "cover": round(r.get("cover_visible", 1.0), 4),
                     "meas_mm": round(r.get("meas_e3d_mm_med_flight", 0), 2),
                     "ekf_pos_cm": round(100 * r.get("ekf_pos_err_flight", 0), 2),
                     "ekf_vel": round(r.get("ekf_vel_err_flight", 0), 4),
                     "sent_frac": round(r.get("sent_frac", 1.0), 4),
                     "uplink_mbps": round(r.get("uplink_mbps", 0), 4),
                     "age_flight": round(r.get("age_mean_flight", r["config"].get("delay", 0)), 3)})
    with open(os.path.join(args.out, args.summary), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print()
    for r in rows:
        print("  ".join(f"{k}={v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
