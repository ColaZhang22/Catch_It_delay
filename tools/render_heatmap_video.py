"""The per-patch softmax as a continuous video instead of a grid of stills.

What the policy is looking at is a distribution over patches, and it is the
quantity the localisation is computed from -- the predicted pixel is its first
moment -- so animating it animates the mechanism, not an attribution of it.

The teacher drives the robot from privileged state, so the catch itself is never
in question; the student only watches. That isolates the thing being measured:
in a scene with distractors the control problem is unchanged and only the image
becomes ambiguous, so any wandering of the bright patch is the image's doing.

    python tools/render_heatmap_video.py --episodes 3 --distractors 2 \
        --out outputs/heatmap_three_objects.mp4

Run it through tools/safe_run.sh, and never beside another rendering job.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MUJOCO_GL", "egl")

import cv2 as cv
import imageio
import mujoco
import numpy as np
import torch

import visual_common as vc
from gym_dcmm.algs.ppo_dcmm.models_visual import (
    OBJECT_SLICE, PROPRIO_INDEX, VisualPolicyRecurrent, patchify, sample_tokens)

# The softmax is extremely peaked: a single patch routinely carries >0.9 and the
# runner-up sits near 1e-7, so a linear scale draws a binary mask. Log, with the
# floor below that runner-up, is the only mapping that shows a tail at all.
LOG_FLOOR = -9.0
GLOW_RGB = np.array([0.98, 0.70, 0.22])
INK = (255, 255, 255)
SHADOW = (0, 0, 0)


def build_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck["args"]
    m = VisualPolicyRecurrent(resolution=224, patch=a["patch"], dim=a["dim"],
                              depth=a["depth"], heads=a["heads"],
                              hidden=a["hidden"]).to(device)
    # checkpoints saved from a torch.compile-wrapped module carry this prefix
    m.load_state_dict({k.replace("_orig_mod.", "", 1): v
                       for k, v in ck["model"].items()})
    m.eval()
    return m, a


def project_geom(env_inner, name, resolution):
    """Pinhole-project one geom into the head camera. Mirrors vc.project_ball."""
    m, d = env_inner.Dcmm.model, env_inner.Dcmm.data
    cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "top")
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
    if gid < 0:
        return None
    rel = d.geom_xpos[gid] - d.cam_xpos[cam]
    local = d.cam_xmat[cam].reshape(3, 3).T @ rel
    depth = -local[2]
    if depth <= 1e-6:
        return None
    f = (resolution / 2.0) / math.tan(math.radians(m.cam_fovy[cam]) / 2.0)
    u = local[0] / depth * f + resolution / 2.0
    v = -local[1] / depth * f + resolution / 2.0
    if not (0 <= u < resolution and 0 <= v < resolution):
        return None
    return np.array([u, v], dtype=np.float32)


def glow(frame, weight, index, side, patch, dim, floor):
    """Light the frame by patch probability; everything unused recedes."""
    dense = np.zeros(side * side, dtype=np.float64)
    dense[index] = weight
    g = np.log10(np.maximum(dense, 10.0 ** floor))
    g = np.clip((g - floor) / (0.0 - floor), 0.0, 1.0)
    # nearest-neighbour upsample: a patch is a patch, never a smooth blob
    gpix = np.kron(g.reshape(side, side), np.ones((patch, patch)))
    f = frame.astype(np.float32) / 255.0
    lit = f * (dim + (1.0 - dim) * gpix)[..., None]
    lit += (gpix ** 2.2)[..., None] * GLOW_RGB * 0.45
    return (np.clip(lit, 0, 1) * 255).astype(np.uint8)


def text(img, s, xy, scale=0.42):
    cv.putText(img, s, xy, cv.FONT_HERSHEY_SIMPLEX, scale, SHADOW, 3, cv.LINE_AA)
    cv.putText(img, s, xy, cv.FONT_HERSHEY_SIMPLEX, scale, INK, 1, cv.LINE_AA)


def trace_strip(hist, width, height, cursor):
    """Normalised entropy over the episode so far, with a cursor at 'now'."""
    strip = np.full((height, width, 3), 18, np.uint8)
    for frac, y in ((0.0, height - 12), (1.0, 12)):
        cv.line(strip, (34, y), (width - 6, y), (55, 55, 55), 1)
        cv.putText(strip, f"{frac:.0f}", (8, y + 4), cv.FONT_HERSHEY_SIMPLEX,
                   0.35, (150, 150, 150), 1, cv.LINE_AA)
    cv.putText(strip, "H / log K", (8, 26), cv.FONT_HERSHEY_SIMPLEX, 0.38,
               (190, 190, 190), 1, cv.LINE_AA)
    if len(hist) > 1:
        n = max(len(hist), 2)
        xs = 34 + (np.arange(len(hist)) / (n - 1)) * (width - 42)
        ys = (height - 12) - np.clip(np.array(hist), 0, 1) * (height - 24)
        pts = np.stack([xs, ys], 1).astype(np.int32)
        cv.polylines(strip, [pts], False, (56, 168, 248), 2, cv.LINE_AA)
        cx = int(xs[cursor]) if cursor < len(xs) else int(xs[-1])
        cv.line(strip, (cx, 10), (cx, height - 10), (250, 200, 90), 1)
    return strip


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="outputs/vp_rec_100k/best.pth")
    ap.add_argument("--out", default="outputs/heatmap_video.mp4")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--distractors", type=int, default=2)
    ap.add_argument("--span", type=float, default=0.5)
    ap.add_argument("--style", choices=("distinct", "decoy"), default="distinct",
                    help="decoy: the distractors are the same red as the target, "
                         "so colour alone no longer identifies it")
    ap.add_argument("--stats", default=None, help="write per-condition JSON here")
    ap.add_argument("--tag", default="", help="label for the stats record")
    ap.add_argument("--keep", type=int, default=196, help="patch budget K")
    ap.add_argument("--env-time", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=int, default=2, help="pixel upscale per panel")
    ap.add_argument("--dim", type=float, default=0.16)
    ap.add_argument("--floor", type=float, default=LOG_FLOOR)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    teacher, tn, hn = vc.build_teacher("assets/models/catch_two_stage.pth", device)
    model, targs = build_model(args.policy, device)
    patch = targs["patch"]
    res, side = 224, 224 // patch
    keep = min(args.keep, model.n_patches)
    pstd = tn.running_var.sqrt()[12:15].cpu().numpy()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env = vc.make_image_env(1, res, args.env_time, n_distractors=args.distractors,
                            distractor_span=args.span,
                            distractor_style=args.style)
    inner = env.envs[0].unwrapped
    inner.episode_seed_queue = list(range(args.seed, args.seed + args.episodes + 2))
    distractor_geoms = list(inner.distractor_names)

    S = args.scale
    panel = res * S
    strip_h = 112          # 448 + 112 = 560, a multiple of the 16-px macroblock
    width, height = panel * 2, panel + strip_h
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    writer = imageio.get_writer(
        args.out, fps=args.fps, codec="libx264", quality=8,
        pixelformat="yuv420p", macro_block_size=16,
        output_params=["-profile:v", "baseline", "-level", "4.0",
                       "-movflags", "+faststart"])

    print(f"scene: {args.distractors + 1} thrown bodies ({args.style}), K={keep}, "
          f"{width}x{height} @ {args.fps} fps")
    # The question the distractors pose is not "is the estimate noisier" but
    # "does the model point at the wrong object". Those are different failures
    # and only the second one is what a distractor is for, so count it directly.
    rec = {"tag": args.tag or f"K{keep}_{args.style}", "keep": keep,
           "style": args.style, "distractors": args.distractors,
           "H_vis": [], "H_blind": [], "k90_vis": [], "err": [],
           "n_vis": 0, "n_blind": 0, "n_decoyed": 0, "n_both_vis": 0}

    obs, _ = env.reset()
    hidden = None
    episode, hist = 0, []
    while episode < args.episodes:
        state = torch.from_numpy(vc.raw_state(obs)).to(device)
        norm = vc.normalize(state, tn, hn)
        frame = vc.render_frames(env, res)[0]

        tokens, index = sample_tokens(patchify(
            torch.from_numpy(frame[None]).to(device), patch), keep)
        out = model.forward_step(tokens, index, norm[:, PROPRIO_INDEX], hidden)
        hidden = out["hidden"]

        logit = out["patch_logit"][0].float()
        w = torch.softmax(logit, 0).cpu().numpy()
        idx = index[0].cpu().numpy()
        H = float(-(w * np.log(np.maximum(w, 1e-12))).sum() / math.log(len(w)))
        order = np.sort(w)[::-1]
        k90 = int((np.cumsum(order) < 0.90).sum() + 1)
        uv_hat = out["uv"][0].float().cpu().numpy()
        vis_hat = float(torch.sigmoid(out["vis_logit"][0]).cpu())
        err = float(np.linalg.norm(
            (out["state"][0, :3].cpu().numpy() - norm[0, 12:15].cpu().numpy()) * pstd))
        hist.append(H)

        # left: the frame lit by patch probability.  right: the raw frame with
        # where the model says the target is, against where it actually is.
        lit = cv.resize(glow(frame, w, idx, side, patch, args.dim, args.floor),
                        (panel, panel), interpolation=cv.INTER_NEAREST)
        raw = cv.resize(frame, (panel, panel), interpolation=cv.INTER_NEAREST)
        uv_true = project_geom(inner, "object", res)
        duv = [project_geom(inner, n, res) for n in distractor_geoms]
        if uv_true is not None:
            rec["n_vis"] += 1
            rec["H_vis"].append(H); rec["k90_vis"].append(k90); rec["err"].append(err)
            seen = [p for p in duv if p is not None]
            if seen:
                rec["n_both_vis"] += 1
                d_target = float(np.linalg.norm(uv_hat - uv_true))
                d_near = min(float(np.linalg.norm(uv_hat - p)) for p in seen)
                # "decoyed": the predicted pixel sits nearer a distractor than
                # the thing it is supposed to be tracking
                rec["n_decoyed"] += int(d_near < d_target)
        else:
            rec["n_blind"] += 1
            rec["H_blind"].append(H)
        for name, p in zip(distractor_geoms, duv):
            if p is not None:
                cv.drawMarker(raw, (int(p[0] * S), int(p[1] * S)), (170, 170, 170),
                              cv.MARKER_TILTED_CROSS, 14, 1, cv.LINE_AA)
        if uv_true is not None:
            cv.drawMarker(raw, (int(uv_true[0] * S), int(uv_true[1] * S)),
                          (90, 220, 120), cv.MARKER_CROSS, 18, 2, cv.LINE_AA)
        cv.circle(raw, (int(uv_hat[0] * S), int(uv_hat[1] * S)),
                  9, (235, 120, 60), 2, cv.LINE_AA)

        text(lit, f"patch softmax (log scale)   K={keep}", (10, 22), 0.5)
        text(lit, f"H/logK {H:5.3f}    k90 {k90:3d}", (10, panel - 14), 0.5)
        text(raw, "head camera", (10, 22), 0.5)
        text(raw, "o predicted   + target   x distractor", (10, 44))
        text(raw, f"p(visible) {vis_hat:4.2f}   pos err {err:5.3f} m",
             (10, panel - 14), 0.5)

        top = np.concatenate([lit, raw], axis=1)
        out_frame = np.concatenate(
            [top, trace_strip(hist, width, strip_h, len(hist) - 1)], axis=0)
        writer.append_data(out_frame)

        # teacher drives from privileged state: the student only watches, so the
        # episode is a real catch and the heatmap is the only thing under test
        obs, _, term, trunc, _ = env.step(vc.action_to_dict(vc.policy_mu(teacher, norm)))
        if term[0] or trunc[0]:
            episode += 1
            print(f"episode {episode}/{args.episodes}: {len(hist)} frames, "
                  f"mean H/logK {np.mean(hist):.3f}")
            hidden = None
            hist = []

    writer.close()
    env.close()

    def mean(x):
        return float(np.mean(x)) if len(x) else float("nan")
    summary = {
        **{k: rec[k] for k in ("tag", "keep", "style", "distractors",
                               "n_vis", "n_blind", "n_both_vis", "n_decoyed")},
        "H_vis": mean(rec["H_vis"]), "H_blind": mean(rec["H_blind"]),
        "k90_vis": mean(rec["k90_vis"]), "err_vis": mean(rec["err"]),
        "decoy_rate": (rec["n_decoyed"] / rec["n_both_vis"]
                       if rec["n_both_vis"] else float("nan")),
    }
    print(f"wrote {args.out}  ({width}x{height})")
    print(f"[{summary['tag']}] visible {summary['n_vis']}  H/logK {summary['H_vis']:.4f}  "
          f"k90 {summary['k90_vis']:.2f}  err {summary['err_vis']:.4f} m  "
          f"decoyed {summary['n_decoyed']}/{summary['n_both_vis']} "
          f"({summary['decoy_rate']:.1%})")
    if args.stats:
        os.makedirs(os.path.dirname(args.stats) or ".", exist_ok=True)
        old = []
        if os.path.exists(args.stats):
            with open(args.stats) as f:
                old = json.load(f)
        old = [r for r in old if r["tag"] != summary["tag"]] + [summary]
        with open(args.stats, "w") as f:
            json.dump(old, f, indent=2)
        print(f"stats -> {args.stats}")


if __name__ == "__main__":
    main()
