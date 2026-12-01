"""Phase 2: train the cloud's per-frame measurement network (MeasureNet).

Data: gen_placement_data.py. Each frame offers 33 candidate patches -- the 5x5
window around the object plus 8 random far-away patches -- and every training
step draws, per sample and independently, which of them "arrived":

    65%  full     every patch holding object pixels, plus random extras
    15%  partial  only some of the object's patches (selector cut it short)
    20%  absent   none of them (selector missed): found = 0

The total count K is log-uniform in [1, 33], so the network sees one-patch
uplinks as often as crowded ones. Nothing here needs the teacher or closed loop.

    python train_measurer.py --train outputs/placement/train \
        --val outputs/placement/val --out outputs/measurer
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from gym_dcmm.algs.ppo_dcmm.models_measure import (
    FOCAL, P, SIDE, MeasureNet, patch_input, uvz_to_camera)

FIELDS = ["win_rgb", "win_depth", "win_mask", "win_origin", "bg_rgb", "bg_depth",
          "bg_index", "uv", "depth", "visible", "n_pix", "natural"]
WIN = 5
N_CAND = WIN * WIN + 8


class Split:
    def __init__(self, path):
        with open(os.path.join(path, "meta.json")) as f:
            self.n = json.load(f)["frames"]
        self.a = {k: np.load(os.path.join(path, f"{k}.npy"), mmap_mode="r") for k in FIELDS}

    def get(self, idx):
        return {k: torch.from_numpy(np.ascontiguousarray(v[idx])) for k, v in self.a.items()}


def loader(split, batch, shuffle, seed, prefetch=4):
    """Background thread reading sorted index blocks from the memmaps."""
    rng = np.random.RandomState(seed)
    order = rng.permutation(split.n) if shuffle else np.arange(split.n)
    blocks = [np.sort(order[i:i + batch]) for i in range(0, split.n, batch)]
    q: queue.Queue = queue.Queue(maxsize=prefetch)

    def work():
        for b in blocks:
            q.put({k: v.pin_memory() for k, v in split.get(b).items()})
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q.get()
        if item is None:
            return
        yield item


def candidates(b, dev):
    """33 candidate patches per frame: tokens, depth, gt mask, grid index."""
    B = b["uv"].shape[0]

    def tiles(x):        # (B, 80, 80, ...) -> (B, 25, 16, 16, ...)
        s = x.shape[3:]
        x = x.reshape(B, WIN, P, WIN, P, *s).transpose(2, 3)
        return x.reshape(B, WIN * WIN, P, P, *s)

    rgb = torch.cat((tiles(b["win_rgb"]), b["bg_rgb"]), 1).to(dev, non_blocking=True)
    dep = torch.cat((tiles(b["win_depth"].int()), b["bg_depth"].int()), 1).to(dev, non_blocking=True)
    msk = torch.cat((tiles(b["win_mask"]),
                     torch.zeros(B, 8, P, P, dtype=torch.uint8)), 1).to(dev, non_blocking=True)
    o = b["win_origin"].long()
    dr = torch.arange(WIN).repeat_interleave(WIN)
    dc = torch.arange(WIN).repeat(WIN)
    widx = (o[:, :1] + dr) * SIDE + (o[:, 1:] + dc)
    idx = torch.cat((widx, b["bg_index"].long()), 1).to(dev)
    return rgb, dep, msk.float(), idx


def draw_subsets(counts, gen, mix=(0.65, 0.15, 0.20), k_cap=N_CAND, scenario=None):
    """Which candidates arrive. Returns (order (B, C), K (B,))."""
    B, C = counts.shape
    dev = counts.device
    obj = counts > 0
    if scenario is None:
        u = torch.rand(B, device=dev, generator=gen)
        full = u < mix[0]
        partial = (u >= mix[0]) & (u < mix[0] + mix[1])
    else:
        full = torch.full((B,), scenario == "full", device=dev)
        partial = torch.full((B,), scenario == "partial", device=dev)
    absent = ~(full | partial)
    nobj = obj.sum(1)
    drop = obj & (torch.rand(B, C, device=dev, generator=gen) < 0.5) & partial[:, None]
    big = torch.where(obj, counts, torch.full_like(counts, -1)).argmax(1)
    small = torch.where(obj, counts, torch.full_like(counts, 1e9)).argmin(1)
    rows = torch.arange(B, device=dev)
    alld = partial & (drop.sum(1) == nobj) & (nobj > 0)
    drop[rows[alld], big[alld]] = False                      # keep at least one
    nod = partial & (drop.sum(1) == 0) & (nobj >= 2)
    drop[rows[nod], small[nod]] = True                       # drop at least one
    excl = drop | (obj & absent[:, None])
    must = obj & ~excl
    avail = C - excl.sum(1)
    kt = torch.exp(torch.rand(B, device=dev, generator=gen) * math.log(k_cap)).round().long()
    K = torch.minimum(torch.maximum(kt, must.sum(1)), avail).clamp_min(1)
    score = torch.rand(B, C, device=dev, generator=gen) + 10.0 * must - 100.0 * excl
    order = torch.argsort(score, 1, descending=True)
    return order, K


def assemble(rgb, dep, msk, idx, order, K):
    kmax = int(K.max())
    o = order[:, :kmax]
    g = lambda x: torch.gather(x, 1, o.view(*o.shape, *([1] * (x.dim() - 2))).expand(
        -1, -1, *x.shape[2:]))
    pix, z = patch_input(g(rgb), g(dep))
    valid = torch.arange(kmax, device=K.device)[None] < K[:, None]
    m = g(msk) * valid[..., None, None]
    return pix, z, torch.gather(idx, 1, o), valid, m


def losses(out, m, valid, uv, zgt, visible):
    cnt = m.sum((-1, -2))
    found = cnt.sum(1) >= 2
    bce = F.binary_cross_entropy_with_logits(
        out["mask_logit"], m, pos_weight=torch.tensor(4.0, device=m.device),
        reduction="none").mean((-1, -2))
    l_mask = (bce * valid).sum() / valid.sum()
    q = torch.sigmoid(out["mask_logit"]) * valid[..., None, None]
    inter = (q * m).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (q.sum((1, 2, 3)) + m.sum((1, 2, 3)) + 1)
    l_dice = dice[found].mean() if found.any() else dice.sum() * 0
    t = cnt / cnt.sum(1, keepdim=True).clamp_min(1)
    logw = torch.where(valid, torch.log_softmax(out["patch_logit"], 1), torch.zeros_like(t))
    l_soft = -(t * logw).sum(1)[found].mean() if found.any() else logw.sum() * 0
    l_found = F.binary_cross_entropy_with_logits(out["found_logit"], found.float())
    sel = found & visible
    e = out["uv"] - uv
    ez = out["z"] - zgt
    l_uv = F.huber_loss(e, torch.zeros_like(e), delta=1.0, reduction="none").sum(-1)[sel].mean()
    l_z = F.huber_loss(ez * 100, torch.zeros_like(ez), delta=1.0, reduction="none")[sel].mean()
    ls, lz = out["log_sig_uv"], out["log_sig_z"]
    nll = (0.5 * (e.detach() ** 2).sum(-1) * torch.exp(-2 * ls) + 2 * ls
           + 0.5 * ez.detach() ** 2 * torch.exp(-2 * lz) + lz)[sel].mean()
    total = l_mask + l_dice + 0.5 * l_soft + 0.5 * l_found + 2 * l_uv + l_z + 0.05 * nll
    return total, {"mask": l_mask.item(), "dice": l_dice.item(), "soft": l_soft.item(),
                   "found": l_found.item(), "uv": l_uv.item(), "z": l_z.item(),
                   "nll": nll.item()}


@torch.no_grad()
def evaluate(net, split, dev, batch=512, max_frames=16000, seed=123):
    """Fixed-seed subsets; full / partial / absent scored separately."""
    net.eval()
    gen = torch.Generator(device=dev)
    rec = {s: [] for s in ("full", "partial", "absent")}
    n = 0
    for b in loader(split, batch, False, 0):
        if n >= max_frames:
            break
        n += len(b["uv"])
        rgb, dep, msk, idx = candidates(b, dev)
        counts = msk.sum((-1, -2))
        uv = b["uv"].to(dev).float()
        zgt = b["depth"][:, 0].to(dev).float()
        vis = b["visible"].to(dev)
        nat = b["natural"].to(dev)
        for s in rec:
            gen.manual_seed(seed + n)
            order, K = draw_subsets(counts, gen, scenario=s)
            pix, z, ix, valid, m = assemble(rgb, dep, msk, idx, order, K)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(pix, z, ix, valid)
            found_gt = m.sum((1, 2, 3)) >= 2
            pc = uvz_to_camera(out["uv"], out["z"])
            gc = uvz_to_camera(uv, zgt)
            rec[s].append({
                "found_gt": found_gt, "found_p": torch.sigmoid(out["found_logit"]),
                "vis": vis, "nat": nat, "K": K,
                "e_uv": (out["uv"] - uv).norm(dim=-1), "e_z": out["z"] - zgt,
                "e_3d": (pc - gc).norm(dim=-1), "z": zgt,
                "sig_uv": out["log_sig_uv"].exp(), "sig_z": out["log_sig_z"].exp(),
                "e_u": out["uv"] - uv, "H": out["entropy"],
                "cover": m.sum((1, 2, 3)) / torch.from_numpy(
                    np.asarray(b["n_pix"])).to(dev).float().clamp_min(1),
            })
    res = {}
    for s, rows in rec.items():
        r = {k: torch.cat([x[k] for x in rows]).float().cpu().numpy() for k in rows[0]}
        fg = r["found_gt"] > 0.5
        fp = r["found_p"] > 0.5
        res[f"{s}/found_acc"] = float((fg == fp).mean())
        if s == "absent":
            continue
        sel = fg & (r["vis"] > 0.5)
        e3 = r["e_3d"][sel]
        res[f"{s}/recall"] = float(fp[fg].mean())
        res[f"{s}/uv_px_med"] = float(np.median(r["e_uv"][sel]))
        res[f"{s}/uv_px_p90"] = float(np.percentile(r["e_uv"][sel], 90))
        res[f"{s}/z_mm_med"] = float(np.median(np.abs(r["e_z"][sel])) * 1000)
        res[f"{s}/z_bias_mm"] = float(np.mean(r["e_z"][sel]) * 1000)
        res[f"{s}/e3d_mm_med"] = float(np.median(e3) * 1000)
        res[f"{s}/e3d_mm_mean"] = float(np.mean(e3) * 1000)
        res[f"{s}/e3d_mm_p90"] = float(np.percentile(e3, 90) * 1000)
        # calibration: normalised errors should have unit std per axis
        zu = (r["e_u"][sel] / r["sig_uv"][sel, None]).ravel()
        zz = r["e_z"][sel] / r["sig_z"][sel]
        res[f"{s}/calib_uv"] = float(np.sqrt(np.mean(zu ** 2)))
        res[f"{s}/calib_z"] = float(np.sqrt(np.mean(zz ** 2)))
        res[f"{s}/H_med"] = float(np.median(r["H"][sel]))
        if s == "full":
            for lo, hi in ((0, 1.2), (1.2, 1.8), (1.8, 2.6), (2.6, 9)):
                bsel = sel & (r["z"] >= lo) & (r["z"] < hi)
                if bsel.sum() > 20:
                    res[f"full/e3d_mm_med_z{lo}-{hi}"] = float(np.median(r["e_3d"][bsel]) * 1000)
            ns = sel & (r["nat"] > 0.5)
            res["full/e3d_mm_med_natural"] = float(np.median(r["e_3d"][ns]) * 1000)
    net.train()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="outputs/placement/train")
    p.add_argument("--val", default="outputs/placement/val")
    p.add_argument("--out", default="outputs/measurer")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu-frac", type=float, default=0.55)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(args.gpu_frac)
    torch.manual_seed(args.seed)
    tr, va = Split(args.train), Split(args.val)
    print(f"train {tr.n} frames, val {va.n} frames", flush=True)
    net = MeasureNet(dim=args.dim, depth=args.depth).to(dev)
    print(f"MeasureNet {sum(x.numel() for x in net.parameters())/1e3:.0f}k params", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * math.ceil(tr.n / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps,
                                                pct_start=0.05)
    gen = torch.Generator(device=dev)
    gen.manual_seed(args.seed)
    hist, best, bad = [], float("inf"), 0
    for ep in range(args.epochs):
        t0 = time.time()
        agg, nb = {}, 0
        for b in loader(tr, args.batch, True, args.seed * 1000 + ep):
            rgb, dep, msk, idx = candidates(b, dev)
            # photometric jitter, per sample
            order, K = draw_subsets(msk.sum((-1, -2)), gen)
            pix, z, ix, valid, m = assemble(rgb, dep, msk, idx, order, K)
            gain = 1 + 0.15 * (torch.rand(len(pix), 1, 3, 1, 1, device=dev) * 2 - 1)
            pix = torch.cat(((pix[:, :, :3] + 0.5) * gain - 0.5, pix[:, :, 3:]), 2)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(pix, z, ix, valid)
            loss, parts = losses(out, m, valid, b["uv"].to(dev).float(),
                                 b["depth"][:, 0].to(dev).float(), b["visible"].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
            nb += 1
        tr_loss = {k: v / nb for k, v in agg.items()}
        met = evaluate(net, va, dev)
        score = met["full/e3d_mm_mean"]
        rec = {"epoch": ep, "sec": time.time() - t0, "train": tr_loss, "val": met}
        hist.append(rec)
        with open(os.path.join(args.out, "history.jsonl"), "a" if ep else "w") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"ep {ep:2d} {rec['sec']:.0f}s  " +
              " ".join(f"{k} {v:.3f}" for k, v in tr_loss.items()) +
              f" | e3d med {met['full/e3d_mm_med']:.1f} mean {score:.1f} p90 "
              f"{met['full/e3d_mm_p90']:.1f} mm  uv {met['full/uv_px_med']:.2f}px "
              f"z {met['full/z_mm_med']:.1f}mm  found {met['absent/found_acc']:.3f}/"
              f"{met['full/recall']:.3f}  calib {met['full/calib_uv']:.2f}/"
              f"{met['full/calib_z']:.2f}", flush=True)
        if score < best:
            best, bad = score, 0
            torch.save({"model": net.state_dict(), "args": vars(args), "val": met,
                        "epoch": ep}, os.path.join(args.out, "best.pth"))
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop", flush=True)
                break
    print(f"best val mean 3D error {best:.2f} mm -> {args.out}/best.pth")


if __name__ == "__main__":
    main()
