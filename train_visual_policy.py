"""Phase 1: distil a patch-token visual policy from the frozen privileged teacher.

Trained with random patch dropout across the whole sparsity range, so the policy
that Phase 2's selector will be optimised against is already robust to receiving
only part of the image (see models_visual.sample_tokens).

    python train_visual_policy.py --epochs 30
    python train_visual_policy.py --mode v2 --epochs 30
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
    OBJECT_SLICE, PROPRIO_INDEX, VisualPolicy, VisualPolicyHeatmap, gather_tokens,
    patchify, sample_tokens)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-data", default="outputs/visual_data/train")
    p.add_argument("--val-data", default="outputs/visual_data/val")
    p.add_argument("--checkpoint", default="assets/models/catch_two_stage.pth")
    p.add_argument("--out", default="outputs/visual_policy")
    p.add_argument("--mode", choices=("v1", "v2"), default="v1",
                   help="v1: estimate the object state and reuse the frozen policy; "
                        "v2: predict the action end to end")
    p.add_argument("--patch", type=int, default=16)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--min-keep", type=int, default=4,
                   help="lower end of the random patch budget during training")
    p.add_argument("--lambda-ball", type=float, default=1.0)
    p.add_argument("--head", choices=("pooled", "heatmap"), default="heatmap",
                   help="pooled: regress xyz from the CLS token (the first version); "
                        "heatmap: score each patch and soft-argmax")
    p.add_argument("--lambda-uv", type=float, default=5.0)
    p.add_argument("--lambda-patch", type=float, default=0.5)
    p.add_argument("--lambda-vis", type=float, default=0.1)
    p.add_argument("--eval-keeps", type=int, nargs="*", default=[196, 32, 8, 4, 1])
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
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_split(path):
    data = {k: np.load(os.path.join(path, f"{k}.npy"), mmap_mode="r")
            for k in ("images", "states", "actions", "ball_uv", "ball_vis", "ep_id")}
    with open(os.path.join(path, "meta.json")) as f:
        data["meta"] = json.load(f)
    return data


class Batcher:
    """Images stay on the host as uint8; only the batch is moved to the GPU."""

    def __init__(self, split, device, teacher, track_norm, hand_norm, patch):
        self.images = split["images"]
        self.device = device
        self.patch = patch
        states = torch.from_numpy(np.asarray(split["states"])).to(device)
        with torch.no_grad():
            self.norm_state = vc.normalize(states, track_norm, hand_norm)
            self.teacher_action = vc.policy_mu(teacher, self.norm_state)
        self.proprio = self.norm_state[:, PROPRIO_INDEX]
        self.object_target = self.norm_state[:, OBJECT_SLICE]
        self.ball_uv = torch.from_numpy(np.asarray(split["ball_uv"]).copy()).to(device)
        self.ball_vis = torch.from_numpy(
            np.asarray(split["ball_vis"]).copy()).to(device).float()
        side = split["meta"]["resolution"] // patch
        col = torch.clamp((self.ball_uv[:, 0] / patch).floor().long(), 0, side - 1)
        row = torch.clamp((self.ball_uv[:, 1] / patch).floor().long(), 0, side - 1)
        self.ball_patch = row * side + col          # ground-truth patch index
        self.n = len(states)

    def tokens(self, idx):
        imgs = torch.from_numpy(np.asarray(self.images[idx])).to(self.device)
        return patchify(imgs, self.patch)


def losses(model, batch, idx, tokens, index, teacher, mode, args):
    proprio = batch.proprio[idx]
    extra = {}

    if args.head == "heatmap":
        out = model(tokens, index, proprio)
        ball, action = out["state"], out["action"]
        vis = batch.ball_vis[idx]

        # pixel supervision, only where the ball is actually in frame
        if vis.sum() > 0:
            # in fractions of the image, so the term stays comparable to the
            # action loss instead of swamping it at pixel scale
            res = model.ball.resolution
            uv_err = F.smooth_l1_loss(out["uv"][vis > 0] / res,
                                      batch.ball_uv[idx][vis > 0] / res, beta=2.0 / res)
        else:
            uv_err = tokens.new_zeros(())
        # which received patch holds the ball; undefined when it was not transmitted
        match = index == batch.ball_patch[idx].unsqueeze(1)
        has = match.any(1) & (vis > 0)
        if has.sum() > 0:
            patch_ce = F.cross_entropy(out["patch_logit"][has],
                                       match.float().argmax(1)[has])
        else:
            patch_ce = tokens.new_zeros(())
        vis_loss = F.binary_cross_entropy_with_logits(out["vis_logit"], vis)
        extra = {"uv": uv_err, "patch": patch_ce, "vis": vis_loss,
                 "patch_hit": has.float().mean()}
    else:
        ball, action = model(tokens, index, proprio)

    ball_loss = F.mse_loss(ball, batch.object_target[idx])

    if mode == "v1":
        state_hat = batch.norm_state[idx].clone()
        state_hat[:, OBJECT_SLICE] = ball
        predicted = vc.policy_mu(teacher, state_hat)
    else:
        predicted = action

    delta = predicted - batch.teacher_action[idx]
    action_loss = (delta[:, :2].square().mean() + delta[:, 2:6].square().mean()
                   + delta[:, 6:].square().mean())
    total = action_loss + args.lambda_ball * ball_loss
    if extra:
        total = (total + args.lambda_uv * extra["uv"]
                 + args.lambda_patch * extra["patch"] + args.lambda_vis * extra["vis"])
    return total, action_loss, ball_loss, delta, extra


@torch.no_grad()
def evaluate(model, batch, teacher, mode, keeps, batch_size, device, args):
    model.eval()
    out = {}
    for keep in keeps:
        keep = min(keep, model.n_patches)
        sums = np.zeros(4)
        total = 0
        for start in range(0, batch.n, batch_size):
            idx = torch.arange(start, min(start + batch_size, batch.n), device=device)
            all_tokens = batch.tokens(idx.cpu().numpy())
            tokens, index = sample_tokens(all_tokens, keep)
            _, action_loss, ball_loss, delta, _ = losses(
                model, batch, idx, tokens, index, teacher, mode, args)
            count = len(idx)
            sums += np.array([action_loss.item() * count, ball_loss.item() * count,
                              delta.abs().max().item(), count])
            total += count
        out[f"keep{keep}"] = {
            "action_mse": sums[0] / total,
            "ball_mse": sums[1] / total,
            "max_abs_action_err": sums[2],
        }
    model.train()
    return out


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)

    teacher, track_norm, hand_norm = vc.build_teacher(args.checkpoint, device)
    train_raw, val_raw = load_split(args.train_data), load_split(args.val_data)
    res = train_raw["meta"]["resolution"]

    cls = VisualPolicyHeatmap if args.head == "heatmap" else VisualPolicy
    model = cls(resolution=res, patch=args.patch, dim=args.dim,
                depth=args.depth, heads=args.heads).to(device)
    if args.compile:
        model = torch.compile(model)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"visual policy: {model.n_patches} patches of {args.patch}x{args.patch}, "
          f"{n_params/1e6:.2f} M params, mode={args.mode}, head={args.head}")

    train = Batcher(train_raw, device, teacher, track_norm, hand_norm, args.patch)
    val = Batcher(val_raw, device, teacher, track_norm, hand_norm, args.patch)
    print(f"train {train.n} frames | val {val.n} frames")

    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    steps_per_epoch = max(1, train.n // args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps_per_epoch)
    history = []
    best = float("inf")
    stale = 0
    t0 = time.perf_counter()

    for epoch in range(args.epochs):
        order = torch.randperm(train.n, device=device)
        run = np.zeros(3)
        for step in range(steps_per_epoch):
            idx = order[step * args.batch_size:(step + 1) * args.batch_size]
            all_tokens = train.tokens(idx.cpu().numpy())
            # a fresh budget every step: the policy must cope with any sparsity
            keep = int(np.random.randint(args.min_keep, model.n_patches + 1))
            tokens, index = sample_tokens(all_tokens, keep)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                loss, action_loss, ball_loss, _, _ = losses(
                    model, train, idx, tokens, index, teacher, args.mode, args)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += np.array([loss.item(), action_loss.item(), ball_loss.item()])

        run /= steps_per_epoch
        metrics = evaluate(model, val, teacher, args.mode, args.eval_keeps,
                           args.batch_size, device, args)
        full = metrics[f"keep{min(args.eval_keeps[0], model.n_patches)}"]["action_mse"]
        row = {"epoch": epoch, "train_loss": run[0], "train_action_mse": run[1],
               "train_ball_mse": run[2], "val": metrics,
               "minutes": (time.perf_counter() - t0) / 60}
        history.append(row)
        with open(os.path.join(args.out, "history.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")

        summary = "  ".join(f"{k}:{v['action_mse']:.4f}" for k, v in metrics.items())
        print(f"epoch {epoch:3d}  loss {run[0]:.4f}  action {run[1]:.4f}  "
              f"ball {run[2]:.4f} | val action mse by budget -> {summary}")

        if full < best:
            best = full
            torch.save({"model": getattr(model, "_orig_mod", model).state_dict(), "args": vars(args),
                        "val": metrics, "epoch": epoch},
                       os.path.join(args.out, "best.pth"))
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                print(f"early stop: no validation gain for {stale} epochs")
                break

    print(f"done in {(time.perf_counter() - t0)/60:.1f} min, best val action mse {best:.4f}")
    print(f"checkpoint: {os.path.join(args.out, 'best.pth')}")


if __name__ == "__main__":
    main()
