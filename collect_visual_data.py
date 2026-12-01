"""Roll out the frozen teacher and record what the camera sees.

Produces the dataset the visual policy is distilled from:

    images   uint8   (N, R, R, 3)   head camera
    states   float32 (N, 30)        raw privileged state
    actions  float32 (N, 18)        teacher's deterministic action
    ball_uv  float32 (N, 2)         ball centre in pixels
    ball_vis bool    (N,)           ball inside the frame
    ep_id    int32   (N,)           episode index, for episode-wise splits

    python collect_visual_data.py --frames 20000 --out outputs/visual_data/train
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

import visual_common as vc


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="assets/models/catch_two_stage.pth")
    p.add_argument("--out", default="outputs/visual_data/train")
    p.add_argument("--frames", type=int, default=20000, help="total frames to store")
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--resolution", type=int, default=224)
    p.add_argument("--env-time", type=float, default=2.5)
    p.add_argument("--object-eval", action="store_true")
    p.add_argument("--seed", type=int, default=0,
                   help="drives the episode stream: throw, PID gains, gravity")
    p.add_argument("--construct-seed", type=int, default=4242,
                   help="drives the per-env object shape and size, which _reset_object "
                        "draws once at construction. Train and val must share this or "
                        "they are not the same task.")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)

    policy, track_norm, hand_norm = vc.build_teacher(args.checkpoint, device)
    # object geometry is drawn at construction; seed it separately so a train and a
    # val split can hold the same objects while seeing different throws
    np.random.seed(args.construct_seed)
    env = vc.make_image_env(args.num_envs, args.resolution, args.env_time,
                            args.object_eval)
    np.random.seed(args.seed)
    n_env = args.num_envs
    res = args.resolution

    obs, _ = env.reset()
    # one-off sanity check: the analytic projection must agree with a real render
    err = vc.check_projection(env, res)
    print(f"ball projection check: max error {err:.2f} px "
          f"({'ok' if err < 3.0 else 'TOO LARGE - investigate'})")

    n = args.frames
    # written straight to disk: a large set will not fit in RAM, and the training
    # side already reads these with mmap_mode="r"
    images = np.lib.format.open_memmap(
        os.path.join(args.out, "images.npy"), mode="w+",
        dtype=np.uint8, shape=(n, res, res, 3))
    states = np.zeros((n, vc.STATE_DIM), dtype=np.float32)
    actions = np.zeros((n, vc.ACTION_DIM), dtype=np.float32)
    ball_uv = np.zeros((n, 2), dtype=np.float32)
    ball_vis = np.zeros(n, dtype=bool)
    ep_id = np.zeros(n, dtype=np.int32)

    ep_counter = np.arange(n_env, dtype=np.int32)
    next_ep = n_env
    episodes = touched = held = finished = 0
    touched_now = np.zeros(n_env, dtype=bool)
    gib = n * res * res * 3 / 2**30
    print(f"collecting {n} frames ({gib:.2f} GiB on disk) with {n_env} envs...")

    filled, t0 = 0, time.perf_counter()
    while filled < n:
        take = min(n_env, n - filled)
        sl = slice(filled, filled + take)

        frames = vc.render_frames(env, res)
        uv, vis = vc.project_ball(env, res)
        state_np = vc.raw_state(obs)
        state = torch.from_numpy(state_np).to(device)
        mu = vc.policy_mu(policy, vc.normalize(state, track_norm, hand_norm))

        images[sl] = frames[:take]
        states[sl] = state_np[:take]
        actions[sl] = mu[:take].cpu().numpy()
        ball_uv[sl] = uv[:take]
        ball_vis[sl] = vis[:take]
        ep_id[sl] = ep_counter[:take]
        filled += take

        touched_now |= np.array([e.unwrapped.step_touch for e in env.envs])
        obs, _, terminated, truncated, _ = env.step(vc.action_to_dict(mu))
        done = np.logical_or(terminated, truncated)
        if done.any():
            episodes += int(done.sum())
            finished += int(np.asarray(truncated)[done].sum())
            touched += int((touched_now & done).sum())
            held += int((touched_now & np.asarray(truncated) & done).sum())
            touched_now[done] = False
            for i in np.flatnonzero(done):
                ep_counter[i] = next_ep
                next_ep += 1

        if filled % (n_env * 250) < n_env:
            rate = filled / (time.perf_counter() - t0)
            print(f"  {filled}/{n} frames  {rate:.0f} frames/s  "
                  f"eta {(n - filled) / max(rate, 1e-6) / 60:.1f} min")

    import mujoco
    shapes = []
    for e in env.envs:
        m = e.unwrapped.Dcmm.model
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "object")
        shapes.append({"type": int(m.geom_type[gid]),
                       "size": [round(float(v), 5) for v in m.geom_size[gid]]})
    env.close()
    images.flush()
    del images
    for name, arr in (("states", states), ("actions", actions),
                      ("ball_uv", ball_uv), ("ball_vis", ball_vis), ("ep_id", ep_id)):
        np.save(os.path.join(args.out, f"{name}.npy"), arr)

    meta = {
        "frames": int(n), "resolution": res, "num_envs": n_env,
        "construct_seed": args.construct_seed, "object_shapes": shapes,
        "episodes_completed": episodes,
        "success_loose": finished / max(episodes, 1),   # reached the time limit, ball never fell
        "touch_rate": touched / max(episodes, 1),       # the hand contacted the ball at all
        "success_strict": held / max(episodes, 1),      # contacted AND still up at the limit
        "ball_visible_fraction": float(ball_vis.mean()),
        "projection_max_error_px": err,
        "object_eval": args.object_eval, "seed": args.seed,
        "env_time": args.env_time, "checkpoint": args.checkpoint,
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))
    print(f"saved to {args.out} in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
