"""Score every training snapshot in closed loop, to trace success over training.

Validation MSE is not a stand-in for task success: an earlier run improved its
offline metric while closed-loop success fell, because a recurrent estimator's
errors compound once it drives the robot. The only way to know how success moves
during training is to run the policy.

Snapshots come from `train_visual_recurrent.py --ckpt-every N`; `best.pth` alone
is overwritten and leaves no history.

    python tools/eval_snapshots.py --run outputs/vp_rec_100k --episodes 60
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/vp_rec_100k")
    ap.add_argument("--episodes", type=int, default=60,
                    help="per snapshot per budget; kept small because this is a "
                         "trend, not a headline number")
    ap.add_argument("--keeps", type=int, nargs="*", default=[0, 32])
    ap.add_argument("--num-envs", type=int, default=4)
    ap.add_argument("--teacher-sr", type=float, default=0.813)
    args = ap.parse_args()

    snaps = sorted(glob.glob(os.path.join(args.run, "epoch*.pth")))
    if not snaps:
        raise SystemExit(f"no epoch*.pth under {args.run}; was --ckpt-every set?")
    print(f"{len(snaps)} snapshots x {len(args.keeps)} budgets "
          f"x {args.episodes} episodes")

    results = []
    for snap in snaps:
        epoch = int(os.path.basename(snap)[5:-4])
        for keep in args.keeps:
            tag = f"snap_e{epoch}_k{keep}"
            subprocess.run(
                [PY, "eval_visual_policy.py", "--mode", "visual",
                 "--policy", snap, "--keep", str(keep),
                 "--episodes", str(args.episodes), "--num-envs", str(args.num_envs),
                 "--fixed-set", "--construct-seed", "4242", "--tag", tag],
                cwd=ROOT, check=True,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with open(os.path.join(ROOT, "outputs/visual_eval", f"{tag}.json")) as f:
                d = json.load(f)
            results.append({
                "epoch": epoch, "keep": d["keep"],
                "success_strict": d["success_strict"],
                "ci": d["success_strict_ci"],
                "ball_err_metres": d.get("ball_err_metres"),
                "vel_err_ms": d.get("vel_err_ms"),
                "teacher": args.teacher_sr,
            })
            print(f"  epoch {epoch:4d}  K={d['keep']:3d}  "
                  f"success {d['success_strict']:.3f}")

    out = os.path.join(args.run, "snapshots.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
