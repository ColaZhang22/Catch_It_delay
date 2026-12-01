"""Closed-loop evaluation of the visual policy at a given patch budget.

Covers the first three rows of the experiment plan:

    E0  --mode teacher            privileged state, the success-rate ceiling
    E1  --mode visual --keep all  full image, the visual ceiling
    E2  --mode visual --keep K    random K patches, the selector's lower bound

Reports both success definitions, because the repo's existing one is looser than
it looks: `truncated` only means the episode reached the time limit without the
object hitting the floor, so `step_touch` is tracked separately.

    python eval_visual_policy.py --mode teacher --episodes 200
    python eval_visual_policy.py --mode visual --keep 196 --episodes 200
    python eval_visual_policy.py --mode visual --keep 4 --episodes 200
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import torch

import visual_common as vc
from gym_dcmm.algs.ppo_dcmm.models_visual import (
    OBJECT_SLICE, PROPRIO_INDEX, VisualPolicy, VisualPolicyHeatmap,
    VisualPolicyRecurrent, patchify, sample_tokens)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("teacher", "visual"), default="visual")
    p.add_argument("--policy", default="outputs/visual_policy/best.pth")
    p.add_argument("--checkpoint", default="assets/models/catch_two_stage.pth")
    p.add_argument("--keep", type=int, default=0, help="patches kept, 0 = all")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--env-time", type=float, default=2.5)
    p.add_argument("--object-eval", action="store_true")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out", default="outputs/visual_eval")
    p.add_argument("--tag", default=None)
    p.add_argument("--fixed-set", action="store_true",
                   help="replay a fixed list of episodes so arms are directly paired")
    p.add_argument("--construct-seed", type=int, default=4242,
                   help="pins the per-env object shape, drawn at construction")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def wilson(successes: int, n: int, z: float = 1.96):
    """Wilson score interval: honest at the small counts a first run produces."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


@torch.no_grad()
def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)

    teacher, track_norm, hand_norm = vc.build_teacher(args.checkpoint, device)

    model = patch = res = None
    if args.mode == "visual":
        ckpt = torch.load(args.policy, map_location=device, weights_only=False)
        targs = ckpt["args"]
        patch = targs["patch"]
        res = np.load(os.path.join(targs["train_data"], "images.npy"),
                      mmap_mode="r").shape[1]
        recurrent = "hidden" in targs
        head = "recurrent" if recurrent else targs.get("head", "pooled")
        if recurrent:
            model = VisualPolicyRecurrent(
                resolution=res, patch=patch, dim=targs["dim"], depth=targs["depth"],
                heads=targs["heads"], hidden=targs["hidden"]).to(device)
        else:
            cls = VisualPolicyHeatmap if head == "heatmap" else VisualPolicy
            model = cls(resolution=res, patch=patch, dim=targs["dim"],
                        depth=targs["depth"], heads=targs["heads"]).to(device)
        # checkpoints written from a torch.compile-wrapped model carry an
        # "_orig_mod." prefix on every key
        weights = {k.replace("_orig_mod.", "", 1): v for k, v in ckpt["model"].items()}
        model.load_state_dict(weights)
        model.eval()
        keep = model.n_patches if args.keep <= 0 else min(args.keep, model.n_patches)
        print(f"visual policy from {args.policy} (epoch {ckpt['epoch']}), head={head}, "
              f"{model.n_patches} patches, keeping {keep}")
    else:
        res, keep, recurrent = 224, 0, False

    if args.fixed_set:
        # the object's shape and size come from the global stream at construction,
        # so that has to be pinned before the envs exist, not just per episode
        np.random.seed(args.construct_seed)
    env = vc.make_image_env(args.num_envs, res, args.env_time, args.object_eval)
    n_env = args.num_envs
    if args.fixed_set:
        seeds = list(range(args.episodes + n_env * 2))
        for i, e in enumerate(env.envs):
            e.unwrapped.episode_seed_queue = seeds[i::n_env]
    obs, _ = env.reset()

    episodes = loose = strict = 0
    touched_now = np.zeros(n_env, dtype=bool)
    hidden = None            # GRU state, carried across frames of an episode
    action_sq = ball_sq = frames = 0.0
    ball_err_m, vel_err_ms = [], []

    while episodes < args.episodes:
        state = torch.from_numpy(vc.raw_state(obs)).to(device)
        norm = vc.normalize(state, track_norm, hand_norm)
        reference = vc.policy_mu(teacher, norm)

        if args.mode == "teacher":
            action = reference
        else:
            imgs = torch.from_numpy(vc.render_frames(env, res)).to(device)
            tokens_all = patchify(imgs, patch)
            tokens, index = sample_tokens(tokens_all, keep)
            if recurrent:
                out = model.forward_step(tokens, index, norm[:, PROPRIO_INDEX], hidden)
                hidden = out["hidden"]
                ball = out["state"]
            else:
                out = model(tokens, index, norm[:, PROPRIO_INDEX])
                ball = out["state"] if isinstance(out, dict) else out[0]
            state_hat = norm.clone()
            state_hat[:, OBJECT_SLICE] = ball
            action = vc.policy_mu(teacher, state_hat)

            action_sq += (action - reference).square().mean().item() * n_env
            ball_sq += (ball - norm[:, OBJECT_SLICE]).square().mean().item() * n_env
            # back to metres: the first three object dims are a position
            std = track_norm.running_var.sqrt()[12:15]
            ball_err_m.append(
                ((ball[:, :3] - norm[:, 12:15]) * std).norm(dim=-1).mean().item())
            vstd = track_norm.running_var.sqrt()[15:18]
            vel_err_ms.append(
                ((ball[:, 3:] - norm[:, 15:18]) * vstd).norm(dim=-1).mean().item())
            frames += n_env

        touched_now |= np.array([e.unwrapped.step_touch for e in env.envs])
        obs, _, terminated, truncated, _ = env.step(vc.action_to_dict(action))
        done = np.logical_or(terminated, truncated)
        if done.any():
            if hidden is not None:
                # the env auto-reset; its memory of the finished episode must go too
                hidden = hidden.clone()
                hidden[:, torch.from_numpy(done).to(device), :] = 0.0
            episodes += int(done.sum())
            loose += int(np.asarray(truncated)[done].sum())
            strict += int((touched_now & np.asarray(truncated) & done).sum())
            touched_now[done] = False

    env.close()
    p_l, lo_l, hi_l = wilson(loose, episodes)
    p_s, lo_s, hi_s = wilson(strict, episodes)
    result = {
        "mode": args.mode, "keep": keep, "episodes": episodes,
        "success_loose": p_l, "success_loose_ci": [lo_l, hi_l],
        "success_strict": p_s, "success_strict_ci": [lo_s, hi_s],
        "action_mse_vs_teacher": action_sq / frames if frames else None,
        "ball_mse_normalized": ball_sq / frames if frames else None,
        "ball_err_metres": float(np.mean(ball_err_m)) if ball_err_m else None,
        "vel_err_ms": float(np.mean(vel_err_ms)) if vel_err_ms else None,
        "object_eval": args.object_eval, "seed": args.seed,
    }
    tag = args.tag or f"{args.mode}_keep{keep}"
    with open(os.path.join(args.out, f"{tag}.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
