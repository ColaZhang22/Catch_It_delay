"""Choose which patches to transmit from the cloud's own heatmap.

The heatmap is computed on the cloud, from tokens that have already arrived, so
it cannot select the frame it was computed from. It can select the *next* one:
the cloud returns a patch list, the edge sends those patches at t+1. That keeps
all the intelligence on the cloud side and costs the uplink nothing -- a 196-bit
bitmap is 25 bytes against the kilobytes the patches themselves cost.

Three selectors, so the gap between "choosing well" and "being able to use a
clustered subset at all" stays visible:

    random   uniform, the current baseline -- P(ball patch sent) = K/196
    guided   last frame's softmax, dilated to cover one frame of motion,
             plus an exploration quota so a lost track can be recovered
    oracle   the ground-truth ball patch, dilated; the ceiling for any selector

The model was trained on uniform subsets, so a clustered one is off-distribution
for it. That is a real risk here and the oracle arm is what separates it from a
selection failure: if even the oracle does not help, the problem is the model's,
not the selector's.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

import visual_common as vc
from gym_dcmm.algs.ppo_dcmm.models_visual import (
    OBJECT_SLICE, PROPRIO_INDEX, VisualPolicyRecurrent, patchify, gather_tokens)


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def dilate(prior: torch.Tensor, side: int, radius: int) -> torch.Tensor:
    """Spread each patch's score over its neighbourhood.

    Between two frames the ball moves several pixels, so the patch that mattered
    at t is often not the one that matters at t+1; without this the selector
    tracks one frame behind and loses the ball whenever it crosses a boundary.
    """
    if radius <= 0:
        return prior
    x = prior.reshape(-1, 1, side, side)
    k = 2 * radius + 1
    return F.max_pool2d(x, k, stride=1, padding=radius).reshape(prior.shape)


def select(mode, prior, truth_patch, keep, n_patches, side, radius, explore, rng,
           device):
    """-> index (B, keep), the patches the edge is told to send next frame."""
    b = prior.shape[0]
    if mode == "random":
        return torch.rand(b, n_patches, device=device, generator=rng).topk(
            keep, dim=1, largest=False).indices.sort(dim=1).values

    if mode == "oracle":
        score = torch.zeros(b, n_patches, device=device)
        ok = truth_patch >= 0
        if ok.any():
            score[ok, truth_patch[ok]] = 1.0
    else:
        score = prior
    score = dilate(score, side, radius)

    n_explore = min(int(round(explore * keep)), keep)
    n_focus = keep - n_explore
    # break ties at random, or the flat regions of the prior always resolve to
    # the same low patch indices and the "exploration" explores nothing
    noise = torch.rand(b, n_patches, device=device, generator=rng)
    chosen = (score + 1e-6 * noise).topk(n_focus, dim=1).indices if n_focus else \
        torch.zeros(b, 0, dtype=torch.long, device=device)
    if n_explore:
        mask = torch.zeros(b, n_patches, dtype=torch.bool, device=device)
        mask.scatter_(1, chosen, True)
        r = torch.rand(b, n_patches, device=device, generator=rng)
        r[mask] = -1.0                      # never re-pick what focus already has
        chosen = torch.cat((chosen, r.topk(n_explore, dim=1).indices), dim=1)
    return chosen.sort(dim=1).values


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="outputs/vp_rec_100k/best.pth")
    p.add_argument("--select", choices=("random", "guided", "oracle"),
                   default="guided")
    p.add_argument("--keep", type=int, default=32)
    p.add_argument("--radius", type=int, default=1,
                   help="dilation rings; 1 -> a 3x3 block around each hot patch")
    p.add_argument("--explore", type=float, default=0.25,
                   help="fraction of the budget spent off the prior, so a lost "
                        "track can be picked up again")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--construct-seed", type=int, default=4242)
    p.add_argument("--tag", default=None)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    tag = args.tag or f"sel_{args.select}_k{args.keep}"

    device = torch.device(args.device)
    np.random.seed(12345)
    torch.manual_seed(12345)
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
    n_patches = model.n_patches
    keep = min(args.keep, n_patches)

    np.random.seed(args.construct_seed)
    env = vc.make_image_env(args.num_envs, res, 2.5, False)
    n = args.num_envs
    seeds = list(range(args.episodes + n * 2))
    for i, e in enumerate(env.envs):
        e.unwrapped.episode_seed_queue = seeds[i::n]
    obs, _ = env.reset()

    rng = torch.Generator(device=device)
    rng.manual_seed(999)
    prior = torch.full((n, n_patches), 1.0 / n_patches, device=device)
    hidden = None
    touched = np.zeros(n, dtype=bool)
    eps = loose = strict = 0
    hits = vis_frames = 0
    pstd = tn.running_var.sqrt()[12:15]
    vstd = tn.running_var.sqrt()[15:18]
    perr, verr = [], []

    while eps < args.episodes:
        state = torch.from_numpy(vc.raw_state(obs)).to(device)
        norm = vc.normalize(state, tn, hn)
        uv_true, vis_true = vc.project_ball(env, res)
        truth = torch.from_numpy(vc.uv_to_patch(uv_true, res, patch)).to(device)

        index = select(args.select, prior, truth, keep, n_patches, side,
                       args.radius, args.explore, rng, device)
        imgs = torch.from_numpy(vc.render_frames(env, res)).to(device)
        tokens = gather_tokens(patchify(imgs, patch), index)

        out = model.forward_step(tokens, index, norm[:, PROPRIO_INDEX], hidden)
        hidden = out["hidden"]
        # the heatmap over the patches that arrived becomes the next frame's prior
        w = torch.softmax(out["patch_logit"].float(), dim=1)
        prior = torch.zeros(n, n_patches, device=device).scatter_(1, index, w)

        sent = (index == truth.unsqueeze(1)).any(1).cpu().numpy()
        v = vis_true & (truth.cpu().numpy() >= 0)
        hits += int((sent & v).sum())
        vis_frames += int(v.sum())
        ball = out["state"]
        perr.append(((ball[:, :3] - norm[:, 12:15]) * pstd).norm(dim=-1).mean().item())
        verr.append(((ball[:, 3:] - norm[:, 15:18]) * vstd).norm(dim=-1).mean().item())

        sh = norm.clone()
        sh[:, OBJECT_SLICE] = ball
        touched |= np.array([e.unwrapped.step_touch for e in env.envs])
        obs, _, term, trunc, _ = env.step(
            vc.action_to_dict(vc.policy_mu(teacher, sh)))
        done = np.logical_or(term, trunc)
        if done.any():
            d = torch.from_numpy(done).to(device)
            hidden = hidden.clone()
            hidden[:, d, :] = 0.0
            prior[d] = 1.0 / n_patches       # a new episode starts with no prior
            eps += int(done.sum())
            loose += int(np.asarray(trunc)[done].sum())
            strict += int((touched & np.asarray(trunc) & done).sum())
            touched[done] = False
    env.close()

    ps, lo, hi = wilson(strict, eps)
    r = {
        "tag": tag, "select": args.select, "keep": keep, "radius": args.radius,
        "explore": args.explore, "episodes": eps,
        "success_strict": ps, "ci": [lo, hi],
        "hit_rate": hits / max(vis_frames, 1),
        "ball_err_metres": float(np.mean(perr)),
        "vel_err_ms": float(np.mean(verr)),
    }
    os.makedirs("outputs/visual_eval", exist_ok=True)
    with open(f"outputs/visual_eval/{tag}.json", "w") as f:
        json.dump(r, f, indent=2)
    print(f"{args.select:7s} K={keep:3d} r={args.radius} explore={args.explore:.2f}  "
          f"hit {r['hit_rate']:6.1%}  pos {r['ball_err_metres']:.4f} m  "
          f"vel {r['vel_err_ms']:.4f} m/s  success {ps:.3f} [{lo:.3f},{hi:.3f}]")


if __name__ == "__main__":
    main()
