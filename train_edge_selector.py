"""The edge-side selector: which patches are worth the uplink.

The cloud's heatmap cannot choose the frame it was computed from, so if the
selection is to be made before transmission it has to be made on the edge. The
design only survives if that is far cheaper than doing the whole job there, and
the asymmetry it rests on is real: locating the object on a 14x14 grid is a
single-frame, low-resolution question, while its 3D state is not -- with the
recurrence removed the cloud model's position error goes from 0.033 m to 1.35 m.

The risk is equally concrete. The object spans 2-6 px in a 224 px frame, so at
56x56 it is under two pixels and at 28x28 it is sub-pixel. Cheapness and
visibility pull against each other, and where the trade-off breaks is measured
here rather than assumed.

    python train_edge_selector.py --res 56 --chans 8 16 16

Reports the hit rate -- the fraction of visible frames whose object patch is
inside the selector's top-K -- because that, not top-1 accuracy, is what the
uplink budget actually buys.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeSelector(nn.Module):
    """Downsampled frame -> one score per 14x14 patch, plus a visibility bit."""

    def __init__(self, res=56, chans=(8, 16, 16), side=14):
        super().__init__()
        self.res, self.side = res, side
        layers, c_in = [], 3
        for c in chans:
            layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c
        self.body = nn.Sequential(*layers)
        self.score = nn.Conv2d(c_in, 1, 1)
        self.visible = nn.Linear(c_in, 1)
        # the body halves the resolution once per stage; the score map has to
        # land on the 14x14 patch grid whatever that leaves
        self.out = res // (2 ** len(chans))

    def forward(self, x):                      # x (B, 3, res, res) float in [0,1]
        h = self.body(x)
        s = self.score(h)
        if s.shape[-1] != self.side:
            s = F.interpolate(s, size=(self.side, self.side), mode="bilinear",
                              align_corners=False)
        return s.flatten(1), self.visible(h.mean((2, 3))).squeeze(-1)


def load_split(path, res, cache_dir, patch=16, side=14):
    """Average-pool every frame to res x res once and keep it; the full stack is
    15 GB and re-reading it each epoch dominates the run otherwise."""
    os.makedirs(cache_dir, exist_ok=True)
    tag = os.path.basename(path.rstrip("/"))
    cache = os.path.join(cache_dir, f"{tag}_{res}.npy")
    imgs = np.load(os.path.join(path, "images.npy"), mmap_mode="r")
    n = len(imgs)
    if os.path.exists(cache):
        small = np.load(cache, mmap_mode="r")
    else:
        small = np.lib.format.open_memmap(cache, mode="w+", dtype=np.uint8,
                                          shape=(n, res, res, 3))
        f = 224 // res
        for i in range(0, n, 2000):
            blk = torch.from_numpy(np.asarray(imgs[i:i + 2000])).float()
            blk = blk.permute(0, 3, 1, 2)
            blk = F.avg_pool2d(blk, f).permute(0, 2, 3, 1)
            small[i:i + 2000] = blk.round().clamp(0, 255).byte().numpy()
        small.flush()
    uv = np.load(os.path.join(path, "ball_uv.npy"))
    vis = np.load(os.path.join(path, "ball_vis.npy"))
    col = np.clip((uv[:, 0] / patch).astype(np.int64), 0, side - 1)
    row = np.clip((uv[:, 1] / patch).astype(np.int64), 0, side - 1)
    return small, (row * side + col), vis


@torch.no_grad()
def evaluate(model, imgs, target, vis, device, batch=1024, keeps=(1, 4, 8, 32)):
    model.eval()
    hit = {k: 0 for k in keeps}
    seen = correct_vis = 0
    for i in range(0, len(target), batch):
        x = torch.from_numpy(np.asarray(imgs[i:i + batch])).to(device)
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        s, v = model(x)
        t = torch.from_numpy(target[i:i + batch]).to(device)
        m = torch.from_numpy(vis[i:i + batch]).to(device)
        correct_vis += int(((v > 0) == m).sum())
        if m.any():
            for k in keeps:
                top = s[m].topk(k, dim=1).indices
                hit[k] += int((top == t[m].unsqueeze(1)).any(1).sum())
            seen += int(m.sum())
    return {f"hit@{k}": hit[k] / max(seen, 1) for k in keeps} | {
        "vis_acc": correct_vis / len(target), "n_visible": seen}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-data", default="outputs/visual_data/train_100k")
    p.add_argument("--val-data", default="outputs/visual_data/val_100k")
    p.add_argument("--res", type=int, default=56)
    p.add_argument("--chans", type=int, nargs="*", default=[8, 16, 16])
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--cache", default="outputs/edge_cache")
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    out = args.out or f"outputs/edge_sel_r{args.res}_{'_'.join(map(str, args.chans))}"
    os.makedirs(out, exist_ok=True)
    device = torch.device(args.device)

    t0 = time.time()
    tr_i, tr_t, tr_v = load_split(args.train_data, args.res, args.cache)
    va_i, va_t, va_v = load_split(args.val_data, args.res, args.cache)
    print(f"data ready in {time.time()-t0:.0f}s  train {len(tr_t)}  val {len(va_t)}")

    model = EdgeSelector(args.res, tuple(args.chans)).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"selector {args.res}x{args.res} {tuple(args.chans)}  {n_par/1e3:.1f}k params")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    best, hist = 0.0, []
    for ep in range(args.epochs):
        model.train()
        order = np.random.permutation(len(tr_t))
        run = n = 0.0
        for i in range(0, len(order), args.batch):
            idx = np.sort(order[i:i + args.batch])
            x = torch.from_numpy(np.asarray(tr_i[idx])).to(device)
            x = x.permute(0, 3, 1, 2).float().div_(255.0)
            s, v = model(x)
            t = torch.from_numpy(tr_t[idx]).to(device)
            m = torch.from_numpy(tr_v[idx]).to(device)
            loss = F.binary_cross_entropy_with_logits(v, m.float())
            if m.any():
                loss = loss + F.cross_entropy(s[m], t[m])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run += loss.item() * len(idx)
            n += len(idx)
        sched.step()
        met = evaluate(model, va_i, va_t, va_v, device)
        hist.append({"epoch": ep, "train_loss": run / n, **met})
        print(f"  epoch {ep:2d}  loss {run/n:.4f}  " +
              "  ".join(f"{k} {v:.3f}" for k, v in met.items() if k.startswith("hit")) +
              f"  vis {met['vis_acc']:.3f}")
        if met["hit@8"] > best:
            best = met["hit@8"]
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "metrics": met}, os.path.join(out, "best.pth"))
    with open(os.path.join(out, "history.jsonl"), "w") as f:
        for r in hist:
            f.write(json.dumps(r) + "\n")
    print(f"best hit@8 {best:.3f}  ->  {out}/best.pth")
    print("random baseline:  " +
          "  ".join(f"hit@{k} {k/196:.3f}" for k in (1, 4, 8, 32)))


if __name__ == "__main__":
    main()
