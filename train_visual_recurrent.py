"""Phase 1b: the visual policy with memory on the receiving side.

Trains over whole episodes rather than shuffled frames, because the point of the
recurrence is to turn a sequence of noisy single-frame measurements into a
filtered estimate -- the thing a single frame cannot give is velocity.

    python train_visual_recurrent.py --epochs 60
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import visual_common as vc
from gym_dcmm.algs.ppo_dcmm.models_visual import (
    OBJECT_SLICE, PROPRIO_INDEX, VisualPolicyRecurrent, patchify, sample_tokens)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-data", default="outputs/visual_data/train")
    p.add_argument("--val-data", default="outputs/visual_data/val")
    p.add_argument("--checkpoint", default="assets/models/catch_two_stage.pth")
    p.add_argument("--out", default="outputs/vp_recurrent")
    p.add_argument("--mode", choices=("v1", "v2"), default="v1")
    p.add_argument("--patch", type=int, default=16)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--hidden", type=int, default=192)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--episodes-per-batch", type=int, default=6)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--min-keep", type=int, default=4)
    p.add_argument("--lambda-ball", type=float, default=1.0)
    p.add_argument("--lambda-uv", type=float, default=5.0)
    p.add_argument("--lambda-patch", type=float, default=0.5)
    p.add_argument("--lambda-vis", type=float, default=0.1)
    p.add_argument("--eval-keeps", type=int, nargs="*", default=[196, 32, 8, 4])
    p.add_argument("--patience", type=int, default=30,
                   help="stop when validation has not improved for this many epochs; "
                        "a fixed epoch budget either wastes time or, worse, reports a "
                        "model that was still descending")
    p.add_argument("--amp", action="store_true", default=True,
                   help="bf16 autocast; this model is small enough that fp32 leaves "
                        "the tensor cores idle (measured 2.4x) ")
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--compile", action="store_true", default=True,
                   help="fuses the many small kernels (a further 1.4x on top of bf16)")
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--ckpt-every", type=int, default=20,
                   help="also snapshot every N epochs, so closed-loop success can "
                        "be traced over training afterwards; best.pth alone is "
                        "overwritten and leaves no history")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


class Episodes:
    """Frames regrouped into episodes, so the GRU sees them in order."""

    def __init__(self, path, device, teacher, track_norm, hand_norm, patch):
        self.images = np.load(os.path.join(path, "images.npy"), mmap_mode="r")
        ep = np.load(os.path.join(path, "ep_id.npy"))
        states = torch.from_numpy(np.load(os.path.join(path, "states.npy"))).to(device)
        uv = torch.from_numpy(np.load(os.path.join(path, "ball_uv.npy"))).to(device)
        vis = torch.from_numpy(np.load(os.path.join(path, "ball_vis.npy"))).to(device)
        with open(os.path.join(path, "meta.json")) as f:
            res = json.load(f)["resolution"]

        with torch.no_grad():
            self.norm_state = vc.normalize(states, track_norm, hand_norm)
            self.teacher_action = vc.policy_mu(teacher, self.norm_state)
        self.proprio = self.norm_state[:, PROPRIO_INDEX]
        self.object_target = self.norm_state[:, OBJECT_SLICE]
        self.ball_uv = uv
        self.ball_vis = vis.float()
        side = res // patch
        col = torch.clamp((uv[:, 0] / patch).floor().long(), 0, side - 1)
        row = torch.clamp((uv[:, 1] / patch).floor().long(), 0, side - 1)
        self.ball_patch = row * side + col
        self.patch = patch
        self.device = device
        # contiguous index runs, one per episode
        self.groups = [np.flatnonzero(ep == e) for e in np.unique(ep)]
        self.groups = [g for g in self.groups if len(g) >= 4]
        self.max_len = max(len(g) for g in self.groups)

    def batch(self, group_ids, keep):
        """Padded (B, T, ...) tensors plus a validity mask."""
        groups = [self.groups[i] for i in group_ids]
        t = max(len(g) for g in groups)
        b = len(groups)
        flat = np.concatenate([np.pad(g, (0, t - len(g)), mode="edge") for g in groups])
        mask = torch.zeros(b, t, device=self.device)
        for i, g in enumerate(groups):
            mask[i, :len(g)] = 1.0

        imgs = torch.from_numpy(np.asarray(self.images[flat])).to(self.device)
        tokens_all = patchify(imgs, self.patch)
        tokens, index = sample_tokens(tokens_all, keep)
        idx = torch.from_numpy(flat).to(self.device)
        k = tokens.shape[1]
        return {
            "tokens": tokens.reshape(b, t, k, -1), "index": index.reshape(b, t, k),
            "proprio": self.proprio[idx].reshape(b, t, -1),
            "target": self.object_target[idx].reshape(b, t, -1),
            "action": self.teacher_action[idx].reshape(b, t, -1),
            "uv": self.ball_uv[idx].reshape(b, t, 2),
            "vis": self.ball_vis[idx].reshape(b, t),
            "ball_patch": self.ball_patch[idx].reshape(b, t),
            "mask": mask,
        }


def masked_mean(value, mask):
    return (value * mask).sum() / mask.sum().clamp(min=1.0)


def losses(model, batch, teacher, mode, args):
    out = model.forward_sequence(batch["tokens"], batch["index"], batch["proprio"])
    mask = batch["mask"]
    b, t = mask.shape

    ball_loss = masked_mean(
        (out["state"] - batch["target"]).square().mean(-1), mask)

    if mode == "v1":
        # rebuild the full normalised state with the predicted object dims
        full = torch.zeros(b * t, 30, device=mask.device)
        full[:, PROPRIO_INDEX] = batch["proprio"].reshape(b * t, -1)
        full[:, OBJECT_SLICE] = out["state"].reshape(b * t, 6)
        predicted = vc.policy_mu(teacher, full).reshape(b, t, -1)
    else:
        predicted = out["action"]

    delta = predicted - batch["action"]
    action_loss = (masked_mean(delta[..., :2].square().mean(-1), mask)
                   + masked_mean(delta[..., 2:6].square().mean(-1), mask)
                   + masked_mean(delta[..., 6:].square().mean(-1), mask))

    res = model.ball.resolution
    vis_mask = mask * batch["vis"]
    uv_loss = masked_mean(
        F.smooth_l1_loss(out["uv"] / res, batch["uv"] / res, beta=2.0 / res,
                         reduction="none").mean(-1), vis_mask)
    sel = batch["index"] == batch["ball_patch"].unsqueeze(-1)
    has = sel.any(-1) & (batch["vis"] > 0) & (mask > 0)
    if has.sum() > 0:
        patch_ce = F.cross_entropy(out["patch_logit"][has],
                                   sel.float().argmax(-1)[has])
    else:
        patch_ce = mask.new_zeros(())
    vis_loss = masked_mean(F.binary_cross_entropy_with_logits(
        out["vis_logit"], batch["vis"], reduction="none"), mask)

    total = (action_loss + args.lambda_ball * ball_loss + args.lambda_uv * uv_loss
             + args.lambda_patch * patch_ce + args.lambda_vis * vis_loss)
    parts = {"uv": float(uv_loss), "patch": float(patch_ce), "vis": float(vis_loss)}
    return total, action_loss, ball_loss, delta, mask, parts


@torch.no_grad()
def evaluate(model, data, teacher, mode, keeps, args):
    model.eval()
    out = {}
    for keep in keeps:
        keep = min(keep, model.n_patches)
        tot = np.zeros(3)
        for start in range(0, len(data.groups), args.episodes_per_batch):
            ids = list(range(start, min(start + args.episodes_per_batch,
                                        len(data.groups))))
            batch = data.batch(ids, keep)
            _, action_loss, ball_loss, _, mask, _ = losses(
                model, batch, teacher, mode, args)
            n = float(mask.sum())
            tot += np.array([action_loss.item() * n, ball_loss.item() * n, n])
        out[f"keep{keep}"] = {"action_mse": tot[0] / tot[2],
                              "ball_mse": tot[1] / tot[2]}
    model.train()
    return out


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)

    teacher, track_norm, hand_norm = vc.build_teacher(args.checkpoint, device)
    train = Episodes(args.train_data, device, teacher, track_norm, hand_norm, args.patch)
    val = Episodes(args.val_data, device, teacher, track_norm, hand_norm, args.patch)
    model = VisualPolicyRecurrent(
        resolution=224, patch=args.patch, dim=args.dim, depth=args.depth,
        heads=args.heads, hidden=args.hidden).to(device)
    if args.compile:
        model = torch.compile(model)
    print(f"recurrent visual policy: {model.n_patches} patches, "
          f"{sum(p.numel() for p in model.parameters())/1e6:.2f} M params")
    print(f"train {len(train.groups)} episodes (max len {train.max_len}) | "
          f"val {len(val.groups)} episodes")

    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    steps = max(1, len(train.groups) // args.episodes_per_batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps)
    best, t0, stale = float("inf"), time.perf_counter(), 0

    for epoch in range(args.epochs):
        order = np.random.permutation(len(train.groups))
        run = np.zeros(6)
        for step in range(steps):
            ids = order[step * args.episodes_per_batch:
                        (step + 1) * args.episodes_per_batch]
            keep = int(np.random.randint(args.min_keep, model.n_patches + 1))
            batch = train.batch(ids, keep)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                loss, action_loss, ball_loss, _, _, parts = losses(
                    model, batch, teacher, args.mode, args)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += np.array([loss.item(), action_loss.item(), ball_loss.item(),
                             parts["uv"], parts["patch"], parts["vis"]])

        run /= steps
        metrics = evaluate(model, val, teacher, args.mode, args.eval_keeps, args)
        key = f"keep{min(args.eval_keeps[0], model.n_patches)}"
        row = {"epoch": epoch, "train_loss": run[0], "train_action_mse": run[1],
               "train_ball_mse": run[2], "train_uv": run[3],
               "train_patch": run[4], "train_vis": run[5], "val": metrics,
               "minutes": (time.perf_counter() - t0) / 60}
        with open(os.path.join(args.out, "history.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
        summary = "  ".join(f"{k}:{v['action_mse']:.4f}" for k, v in metrics.items())
        print(f"epoch {epoch:3d}  loss {run[0]:.4f}  action {run[1]:.4f}  "
              f"ball {run[2]:.4f} | val -> {summary}")

        if args.ckpt_every and epoch % args.ckpt_every == 0:
            torch.save({"model": getattr(model, "_orig_mod", model).state_dict(),
                        "args": vars(args), "val": metrics, "epoch": epoch},
                       os.path.join(args.out, f"epoch{epoch:04d}.pth"))

        if metrics[key]["action_mse"] < best:
            best = metrics[key]["action_mse"]
            torch.save({"model": getattr(model, "_orig_mod", model).state_dict(), "args": vars(args),
                        "val": metrics, "epoch": epoch},
                       os.path.join(args.out, "best.pth"))
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                print(f"early stop: no validation gain for {stale} epochs")
                break

    print(f"done in {(time.perf_counter()-t0)/60:.1f} min, best {best:.4f}")


if __name__ == "__main__":
    main()
