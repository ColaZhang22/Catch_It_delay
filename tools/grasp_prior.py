"""Where a caught object sits in the wrist (link6) frame.

The cloud filter needs this when the object vanishes into the hand at the
catch: no measurement exists, and extrapolating the flight overshoots by one
step of travel (~10 cm) because the hand has stopped the object. Collected from
privileged-teacher rollouts on episode seeds 50000+ (disjoint from the
development 0-299 and test 100000+ sets).

    python tools/grasp_prior.py --episodes 40 --out outputs/grasp_prior.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

import visual_common as vc


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=40)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--seed-offset", type=int, default=50000)
    p.add_argument("--out", default="outputs/grasp_prior.json")
    args = p.parse_args()
    dev = torch.device("cuda:0")
    teacher, tn, hn = vc.build_teacher("assets/models/catch_two_stage.pth", dev)
    np.random.seed(4242)
    env = vc.make_image_env(args.num_envs, 224, 2.5)
    n = args.num_envs
    for i, e in enumerate(env.envs):
        e.unwrapped.episode_seed_queue = list(range(args.seed_offset + i, args.seed_offset + 10000, n))
    obs, _ = env.reset()
    offs, first, done_n = [], [], 0
    touched = np.zeros(n, bool)
    since_touch = np.full(n, -1)
    while done_n < args.episodes:
        for i, e in enumerate(env.envs):
            u = e.unwrapped
            if u.step_touch and u.object_throw:
                touched[i] = True
            if touched[i]:
                since_touch[i] += 1
                d = u.Dcmm.data
                p6, R6 = d.body("link6").xpos, d.body("link6").xmat.reshape(3, 3)
                o = R6.T @ (d.body("object").xpos - p6)
                if np.linalg.norm(o) < 0.25:
                    offs.append(o)
                    if since_touch[i] == 0:
                        first.append(o)
        a = vc.policy_mu(teacher, vc.normalize(torch.from_numpy(vc.raw_state(obs)).to(dev), tn, hn))
        obs, _, term, trunc, _ = env.step(vc.action_to_dict(a))
        for i in np.flatnonzero(np.logical_or(term, trunc)):
            touched[i] = False
            since_touch[i] = -1
            done_n += 1
    env.close()
    offs, first = np.array(offs), np.array(first)
    r = {"mean": offs.mean(0).tolist(), "cov": np.cov(offs.T).tolist(),
         "std": offs.std(0).tolist(), "n": len(offs),
         "first_contact_mean": first.mean(0).tolist(), "first_contact_std": first.std(0).tolist(),
         "n_first": len(first)}
    with open(args.out, "w") as f:
        json.dump(r, f, indent=1)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
