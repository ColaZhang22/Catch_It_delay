"""Phase 2 data: RGB-D frames with exact ball labels, for the per-frame measurer
and the edge selector.

Robot poses come from real teacher rollouts (so arm, hand and occlusions look
the way they will in closed loop). At every control step two frames are
stored:

  natural   the frame as it is (held, in flight, in the hand)
  placed    the ball teleported to a fresh position, then the state restored:
            80% on a ballistic arc drawn from the env's throw distribution,
            20% right next to the wrist (catch / in-hand occlusion cases)

Velocity is not a label -- a single rendered frame carries none (no motion blur);
the filter recovers it from consecutive frames.

Per frame, written to memory-mapped .npy files (RAM here is tight):
  win_rgb    (5x5 patches = 80x80, 3) uint8   window centred on the ball patch
  win_depth  (80x80) uint16 mm               same window
  win_mask   (80x80) uint8                   ball pixels from segmentation
  win_origin (2,) int16                      window's top-left patch (row, col)
  bg_rgb / bg_depth / bg_index               8 random patches outside the window
  low_rgb (56x56x3) / low_depth (56x56)      whole frame, for the edge selector
  patch_count (196,) uint16                  ball pixels per patch
  uv (2,) float32, depth (1,) float32        projected centre, its z-depth (m)
  visible, n_pix, radius_px, natural, cam_pos (3), cam_mat (9), ball_world (3)

    python gen_placement_data.py --out outputs/placement/train --frames 200000 \
        --construct-seeds 1000 1001 1002 1003 1004 1005 1006 1007 1008 1009
    python gen_placement_data.py --out outputs/placement/val --frames 20000 \
        --construct-seeds 4242
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import mujoco
import numpy as np
import torch

import visual_common as vc

RES, P, SIDE = 224, 16, 14
WIN = 5                      # window side, in patches
N_BG = 8
LOW = 56


class FrameRenderer:
    """RGB, metric depth and segmentation from the head camera."""

    def __init__(self, model):
        self.model = model
        self.r = mujoco.Renderer(model, RES, RES)
        self.cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "top")
        self.gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "object")
        self.f = (RES / 2.0) / math.tan(math.radians(model.cam_fovy[self.cam]) / 2.0)
        self.rbound = float(model.geom_rbound[self.gid])

    def render(self, data):
        """RGB, metric z-depth, and the object's visible-pixel mask.

        The mask is a depth difference (object shown vs. hidden), not MuJoCo's
        segmentation pass: with the default 4x MSAA the segmentation IDs blend at
        edges -- mujoco's own decoder then indexes out of range -- and a 2x2 px
        object can lose every pixel. The depth-difference mask is exact where the
        object is the front surface and agrees with the depth image by
        construction, so occlusion by the hand is handled too."""
        r, m = self.r, self.model
        r.update_scene(data, camera=self.cam)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(data, camera=self.cam)
        depth = r.render().copy()
        g0 = int(m.geom_group[self.gid])
        m.geom_group[self.gid] = 5              # group 5 is off in the default vopt
        try:
            r.update_scene(data, camera=self.cam)
            depth_bg = r.render().copy()
        finally:
            m.geom_group[self.gid] = g0
        r.disable_depth_rendering()
        mask = (depth_bg - depth) > 1e-3
        return rgb, depth, mask

    def project(self, data, p_world):
        Rc = data.cam_xmat[self.cam].reshape(3, 3)
        local = Rc.T @ (p_world - data.cam_xpos[self.cam])
        z = -local[2]
        if z <= 1e-6:
            return np.array([-1.0, -1.0]), z, False
        u = local[0] / z * self.f + RES / 2.0
        v = -local[1] / z * self.f + RES / 2.0
        return np.array([u, v]), z, (0 <= u < RES) and (0 <= v < RES)


def sample_arc_position(rng):
    """A point on a throw drawn the way DcmmVecEnv.random_object_pose draws it."""
    x = rng.rand() - 0.5
    y = 2.2 + 0.3 * rng.rand()
    h = 0.7 + 0.3 * rng.rand() if rng.rand() < 0.5 else 1.0 + 0.6 * rng.rand()
    r = 1 + rng.rand()
    a = math.pi * (rng.rand() / 6 + 5 / 12)
    v = np.array([r * math.cos(a), -r * math.sin(a), 0.5 * rng.rand() + 2.0])
    if y > 2.25:
        v[1] -= 0.4
    if h < 1.0:
        v[2] += 1.0
    k = 0.143 + 0.428 * rng.rand()
    g = 9.81 + 0.5 * (2 * rng.rand() - 1)
    t = rng.rand() * 1.4
    e = math.exp(-k * t)
    vinf = np.array([0.0, 0.0, -g / k])
    p = np.array([x, y, h]) + vinf * t + (v - vinf) * (1 - e) / k
    if p[2] < 0.15:                    # below the floor: resample
        return sample_arc_position(rng)
    return p


def random_quat(rng):
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


class Writer:
    """Memory-mapped output. With ``offset`` it writes rows [offset, offset+n)
    of an existing (or newly created) ``total``-row file set, so each construct
    seed can run as its own process: tearing an env set down inside one process
    does not give its memory back (anon RSS grew ~1.2 GB per seed)."""

    def __init__(self, out, n, total=None, offset=0):
        total = total or n
        self.out, self.n, self.i, self.offset = out, offset + n, offset, offset
        os.makedirs(out, exist_ok=True)
        W = WIN * P
        spec = {
            "win_rgb": ((W, W, 3), np.uint8), "win_depth": ((W, W), np.uint16),
            "win_mask": ((W, W), np.uint8), "win_origin": ((2,), np.int16),
            "bg_rgb": ((N_BG, P, P, 3), np.uint8), "bg_depth": ((N_BG, P, P), np.uint16),
            "bg_index": ((N_BG,), np.int16),
            "low_rgb": ((LOW, LOW, 3), np.uint8), "low_depth": ((LOW, LOW), np.uint16),
            "patch_count": ((SIDE * SIDE,), np.uint16),
            "uv": ((2,), np.float32), "depth": ((1,), np.float32),
            "visible": ((), np.bool_), "n_pix": ((), np.int32),
            "radius_px": ((), np.float32), "natural": ((), np.bool_),
            "cam_pos": ((3,), np.float32), "cam_mat": ((9,), np.float32),
            "ball_world": ((3,), np.float32), "env_id": ((), np.int16),
        }
        self.arr = {}
        for k, (shp, dt) in spec.items():
            fn = os.path.join(out, f"{k}.npy")
            if offset > 0 or (total != n and os.path.exists(fn)):
                a = np.load(fn, mmap_mode="r+")
                assert a.shape == (total, *shp), (fn, a.shape)
            else:
                a = np.lib.format.open_memmap(fn, mode="w+", dtype=dt, shape=(total, *shp))
            self.arr[k] = a

    def full(self):
        return self.i >= self.n

    def add(self, rec):
        for k, v in rec.items():
            self.arr[k][self.i] = v
        self.i += 1

    def close(self):
        for a in self.arr.values():
            a.flush()


def make_record(rnd, data, rgb, depth, mask, rng, natural, env_id):
    ball = data.body("object").xpos.copy()
    uv, z, visible = rnd.project(data, ball)
    depth_mm = np.clip(np.nan_to_num(depth) * 1000.0, 0, 65535).astype(np.uint16)
    counts = mask.reshape(SIDE, P, SIDE, P).sum((1, 3)).reshape(-1).astype(np.uint16)
    if visible:
        pr, pc = int(uv[1] // P), int(uv[0] // P)
        # jitter the window so the ball is not always in its centre patch
        pr += rng.randint(-1, 2)
        pc += rng.randint(-1, 2)
    else:
        pr, pc = rng.randint(0, SIDE), rng.randint(0, SIDE)
    r0 = int(np.clip(pr - WIN // 2, 0, SIDE - WIN))
    c0 = int(np.clip(pc - WIN // 2, 0, SIDE - WIN))
    ys, xs = slice(r0 * P, (r0 + WIN) * P), slice(c0 * P, (c0 + WIN) * P)
    inwin = np.zeros((SIDE, SIDE), bool)
    inwin[r0:r0 + WIN, c0:c0 + WIN] = True
    outside = np.flatnonzero(~inwin.reshape(-1))
    bg = rng.choice(outside, N_BG, replace=False)
    bgr, bgc = bg // SIDE, bg % SIDE
    bg_rgb = np.stack([rgb[r * P:(r + 1) * P, c * P:(c + 1) * P] for r, c in zip(bgr, bgc)])
    bg_dep = np.stack([depth_mm[r * P:(r + 1) * P, c * P:(c + 1) * P] for r, c in zip(bgr, bgc)])
    low_rgb = rgb.reshape(LOW, 4, LOW, 4, 3).mean((1, 3)).astype(np.uint8)
    # min-pool: the nearest surface in each 4x4 block, so a 2x2 px object stays
    # a foreground blob instead of vanishing between the sampled pixels
    low_dep = depth_mm.reshape(LOW, 4, LOW, 4).min((1, 3))
    return {
        "win_rgb": rgb[ys, xs], "win_depth": depth_mm[ys, xs],
        "win_mask": mask[ys, xs].astype(np.uint8), "win_origin": (r0, c0),
        "bg_rgb": bg_rgb, "bg_depth": bg_dep, "bg_index": bg,
        "low_rgb": low_rgb, "low_depth": low_dep, "patch_count": counts,
        "uv": uv, "depth": [z], "visible": visible, "n_pix": int(mask.sum()),
        "radius_px": rnd.f * rnd.rbound / max(z, 1e-3), "natural": natural,
        "cam_pos": data.cam_xpos[rnd.cam], "cam_mat": data.cam_xmat[rnd.cam],
        "ball_world": ball, "env_id": env_id,
    }


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=200000)
    p.add_argument("--total-frames", type=int, default=None)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--construct-seeds", type=int, nargs="+", default=[1000])
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--checkpoint", default="assets/models/catch_two_stage.pth")
    p.add_argument("--keep-held", type=float, default=0.25,
                   help="fraction of natural frames kept while the object is held still")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--object-eval", action="store_true",
                   help="unseen mesh objects (x1_xarm6_leap_right_unseen_object.xml)")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    teacher, tn, hn = vc.build_teacher(args.checkpoint, device)
    rng = np.random.RandomState(args.seed)
    writer = Writer(args.out, args.frames, args.total_frames, args.offset)
    per_seed = math.ceil(args.frames / len(args.construct_seeds))
    t0 = time.time()
    env_id = 0
    for cs in args.construct_seeds:
        np.random.seed(cs)
        env = vc.make_image_env(args.num_envs, RES, 2.5, args.object_eval)
        rnds = [FrameRenderer(e.unwrapped.Dcmm.model) for e in env.envs]
        for i, e in enumerate(env.envs):
            e.unwrapped.episode_seed_queue = list(rng.randint(0, 2**31 - 1, size=10000))
        obs, _ = env.reset()
        target = min(writer.n, writer.i + per_seed)
        while writer.i < target:
            state = torch.from_numpy(vc.raw_state(obs)).to(device)
            action = vc.policy_mu(teacher, vc.normalize(state, tn, hn))
            for i, e in enumerate(env.envs):
                if writer.i >= target:
                    break
                inner = e.unwrapped
                m, d = inner.Dcmm.model, inner.Dcmm.data
                rnd = rnds[i]
                if inner.object_throw or rng.rand() < args.keep_held:
                    rgb, dep, mask = rnd.render(d)
                    writer.add(make_record(rnd, d, rgb, dep, mask, rng, True, env_id + i))
                if writer.i >= target:
                    break
                # placed frame: teleport, render, restore
                spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
                saved = np.empty(mujoco.mj_stateSize(m, spec))
                mujoco.mj_getState(m, d, saved, spec)
                if rng.rand() < 0.8:
                    pos = sample_arc_position(rng)
                else:
                    pos = d.body("link6").xpos + rng.uniform(-0.15, 0.15, size=3)
                d.qpos[37:40] = pos
                d.qpos[40:44] = random_quat(rng)
                mujoco.mj_forward(m, d)
                rgb, dep, mask = rnd.render(d)
                writer.add(make_record(rnd, d, rgb, dep, mask, rng, False, env_id + i))
                mujoco.mj_setState(m, d, saved, spec)
                mujoco.mj_forward(m, d)
            obs, *_ = env.step(vc.action_to_dict(action))
            if writer.i % 5000 < 2 * args.num_envs:
                rate = (writer.i - writer.offset) / (time.time() - t0)
                print(f"seed {cs}: {writer.i}/{args.frames} frames, {rate:.0f}/s", flush=True)
        for r in rnds:
            r.r.close()
        env.close()
        env_id += args.num_envs
    writer.close()
    vis = writer.arr["visible"][writer.offset:writer.i]
    meta = {"frames": writer.i, "construct_seeds": args.construct_seeds,
            "offset": writer.offset,
            "visible_frac": float(vis.mean()),
            "natural_frac": float(writer.arr["natural"][writer.offset:writer.i].mean()),
            "seconds": time.time() - t0}
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
