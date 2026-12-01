"""Phase 4: train the edge selector (EdgeSelector, ~10 MMAC per frame).

Input  56x56 RGB-D thumbnail (avg-pooled RGB, min-pooled depth) + the cloud's
       downlinked prediction of where the object will be, as a Gaussian blob.
Output softmax over 196 patches + 1 "absent" class.
Target the share of the object's pixels in each patch (absent = 1 when fewer
       than 2 object pixels are in frame), i.e. the same distribution the cloud
       MeasureNet's patch softmax is trained to -- the edge predicts it from a
       thumbnail, the cloud refines it from raw pixels.

The prior channel is present for half the samples (correct, with random error
and width), wrong for 10% (so the selector does not obey it blindly), absent
otherwise -- the first frames of every episode have no prior.

Reports, on frames whose object is visible, for fixed budgets (top-k) and for
the adaptive budget K(tau) = smallest set holding tau of the softmax mass:
mean K, the fraction of object pixels covered, and how often all are covered.

    python train_selector.py --out outputs/selector
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from gym_dcmm.algs.ppo_dcmm.models_measure import (
    EdgeSelector, entropy, low_input, prior_map)

FIELDS = ["low_rgb", "low_depth", "patch_count", "uv", "visible", "n_pix"]


def load(path):
    with open(os.path.join(path, "meta.json")) as f:
        n = json.load(f)["frames"]
    return {k: torch.from_numpy(np.ascontiguousarray(
        np.load(os.path.join(path, f"{k}.npy"), mmap_mode="r")[:n])) for k in FIELDS}


def make_prior(uv, gen, dev, p_none=0.45, p_wrong=0.10):
    B = len(uv)
    r = torch.rand(B, device=dev, generator=gen)
    s = torch.rand(B, device=dev, generator=gen) * 10.0
    centre = uv + torch.randn(B, 2, device=dev, generator=gen) * s[:, None]
    width = 3.0 + s * (0.5 + torch.rand(B, device=dev, generator=gen)) + \
        6.0 * torch.rand(B, device=dev, generator=gen)
    wrong = r > 1 - p_wrong
    centre[wrong] = torch.rand(int(wrong.sum()), 2, device=dev, generator=gen) * 224
    on = r >= p_none
    return prior_map(centre, width, on.float())


def target(counts):
    tot = counts.sum(1, keepdim=True)
    present = tot[:, 0] >= 2
    t = torch.zeros(len(counts), 197, device=counts.device)
    t[:, :196] = counts / tot.clamp_min(1)
    t[~present] = 0.0
    t[~present, 196] = 1.0
    return t, present


@torch.no_grad()
def evaluate(net, data, dev, prior_mode, batch=1024, taus=(0.8, 0.9, 0.95, 0.99),
             ks=(1, 2, 4, 8, 16), seed=5):
    net.eval()
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    n = len(data["uv"])
    acc = {"n_vis": 0, "n_abs": 0, "abs_ok": 0, "ce": 0.0, "H": [], "K95": [],
           **{f"top{k}_cov": 0.0 for k in ks}, **{f"top{k}_full": 0 for k in ks}}
    for t in taus:
        acc.update({f"tau{t}_K": 0.0, f"tau{t}_cov": 0.0, f"tau{t}_full": 0,
                    f"tau{t}_miss": 0, f"tau{t}_K_abs": 0.0})
    for i in range(0, n, batch):
        b = {k: v[i:i + batch].to(dev) for k, v in data.items()}
        uv = b["uv"].float()
        if prior_mode == "none":
            prior = None
        else:
            prior = make_prior(uv, gen, dev, p_none=0.0, p_wrong=0.0)
        x = low_input(b["low_rgb"], b["low_depth"].int(), prior)
        logit = net(x)
        cnt = b["patch_count"].float()
        tgt, present = target(cnt)
        acc["ce"] += float(-(tgt * torch.log_softmax(logit, 1)).sum(1).sum())
        p = torch.softmax(logit, 1)
        pabs = p[:, -1]
        w = p[:, :-1] / (1 - pabs).clamp_min(1e-6)[:, None]
        H = entropy(w)
        order = torch.argsort(w, 1, descending=True)
        cs = torch.gather(cnt, 1, order).cumsum(1) / cnt.sum(1, keepdim=True).clamp_min(1)
        cw = torch.gather(w, 1, order).cumsum(1)
        vis = present
        acc["n_vis"] += int(vis.sum())
        acc["n_abs"] += int((~vis).sum())
        acc["abs_ok"] += int(((pabs > 0.5) == ~vis).sum())
        acc["H"].append(H[vis].cpu())
        for k in ks:
            acc[f"top{k}_cov"] += float(cs[vis, k - 1].sum())
            acc[f"top{k}_full"] += int((cs[vis, k - 1] > 0.999).sum())
        for t in taus:
            K = ((cw < t).sum(1) + 1).clamp_max(16)
            K = torch.where(pabs > 0.5, torch.zeros_like(K), K)
            cov = torch.where(K > 0, torch.gather(cs, 1, (K - 1).clamp_min(0)[:, None])[:, 0],
                              torch.zeros_like(cs[:, 0]))
            acc[f"tau{t}_K"] += float(K[vis].sum())
            acc[f"tau{t}_K_abs"] += float(K[~vis].sum())
            acc[f"tau{t}_cov"] += float(cov[vis].sum())
            acc[f"tau{t}_full"] += int((cov[vis] > 0.999).sum())
            acc[f"tau{t}_miss"] += int((K[vis] == 0).sum())
            if t == 0.95:
                acc["K95"].append(K[vis].cpu())
    nv, na = max(acc["n_vis"], 1), max(acc["n_abs"], 1)
    H = torch.cat(acc["H"]).numpy()
    K95 = torch.cat(acc["K95"]).numpy()
    res = {"ce": acc["ce"] / n, "absent_acc": acc["abs_ok"] / n,
           "H_med": float(np.median(H)), "expH_med": float(np.median(np.exp(H))),
           "corr_expH_K95": float(np.corrcoef(np.exp(H), K95)[0, 1]) if K95.std() > 0 else 0.0}
    for k in ks:
        res[f"top{k}_cov"] = acc[f"top{k}_cov"] / nv
        res[f"top{k}_full"] = acc[f"top{k}_full"] / nv
    for t in taus:
        res[f"tau{t}_K"] = acc[f"tau{t}_K"] / nv
        res[f"tau{t}_K_absent"] = acc[f"tau{t}_K_abs"] / na
        res[f"tau{t}_cov"] = acc[f"tau{t}_cov"] / nv
        res[f"tau{t}_full"] = acc[f"tau{t}_full"] / nv
        res[f"tau{t}_miss"] = acc[f"tau{t}_miss"] / nv
    net.train()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="outputs/placement/train")
    p.add_argument("--val", default="outputs/placement/val")
    p.add_argument("--out", default="outputs/selector")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu-frac", type=float, default=0.5)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(args.gpu_frac)
    torch.manual_seed(args.seed)
    t0 = time.time()
    tr, va = load(args.train), load(args.val)
    n = len(tr["uv"])
    print(f"loaded {n} + {len(va['uv'])} frames in {time.time()-t0:.0f}s", flush=True)
    net = EdgeSelector().to(dev)
    nparam = sum(x.numel() for x in net.parameters())
    print(f"EdgeSelector {nparam/1e3:.1f}k params", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * math.ceil(n / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.05)
    gen = torch.Generator(device=dev)
    gen.manual_seed(args.seed)
    best = float("inf")
    for ep in range(args.epochs):
        t0 = time.time()
        perm = torch.randperm(n)
        run = 0.0
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            b = {k: v[idx].to(dev, non_blocking=True) for k, v in tr.items()}
            prior = make_prior(b["uv"].float(), gen, dev)
            x = low_input(b["low_rgb"], b["low_depth"].int(), prior)
            # photometric jitter on the thumbnail
            x[:, :3] = (x[:, :3] + 0.5) * (1 + 0.15 * (torch.rand(len(x), 3, 1, 1, device=dev,
                                                                  generator=gen) * 2 - 1)) - 0.5
            tgt, _ = target(b["patch_count"].float())
            loss = -(tgt * torch.log_softmax(net(x), 1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += float(loss) * len(idx)
        m0 = evaluate(net, va, dev, "none")
        m1 = evaluate(net, va, dev, "prior")
        rec = {"epoch": ep, "sec": time.time() - t0, "train_ce": run / n,
               "val_noprior": m0, "val_prior": m1}
        with open(os.path.join(args.out, "history.jsonl"), "a" if ep else "w") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"ep {ep:2d} {rec['sec']:.0f}s train {run/n:.4f} | no-prior: ce {m0['ce']:.4f} "
              f"top1 {m0['top1_cov']:.3f} top4 {m0['top4_cov']:.3f} "
              f"tau.95 K {m0['tau0.95_K']:.2f} cov {m0['tau0.95_cov']:.4f} "
              f"full {m0['tau0.95_full']:.3f} miss {m0['tau0.95_miss']:.4f} abs {m0['absent_acc']:.3f}"
              f" | prior: ce {m1['ce']:.4f} tau.95 K {m1['tau0.95_K']:.2f} "
              f"cov {m1['tau0.95_cov']:.4f}", flush=True)
        score = m0["ce"] + m1["ce"]
        if score < best:
            best = score
            torch.save({"model": net.state_dict(), "args": vars(args),
                        "val_noprior": m0, "val_prior": m1, "epoch": ep},
                       os.path.join(args.out, "best.pth"))
    print(f"best val ce {best:.4f} -> {args.out}/best.pth")


if __name__ == "__main__":
    main()
