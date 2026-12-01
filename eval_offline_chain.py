"""Offline check of the edge -> cloud chain on held-out frames (no physics).

For every validation frame: EdgeSelector picks patches (fixed top-k or adaptive
tau, with or without a prior), MeasureNet measures from exactly those patches,
and the 3D error is scored against ground truth -- per budget, and binned by
the selector's softmax entropy. This isolates perception from control; the
closed loop (eval_pipeline.py) is the final word.

Approximation: the dataset stores the 5x5 window around the object plus 8 far
patches. A selected patch outside those 33 is background by construction and is
dropped (it cannot be fed); the K reported is what the selector chose.

    python eval_offline_chain.py
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from gym_dcmm.algs.ppo_dcmm.models_measure import (
    EdgeSelector, MeasureNet, choose_patches, low_input, patch_input, uvz_to_camera)
from train_measurer import Split, candidates, loader
from train_selector import make_prior


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--val", default="outputs/placement/val")
    p.add_argument("--measurer", default="outputs/measurer/best.pth")
    p.add_argument("--selector", default="outputs/selector/best.pth")
    p.add_argument("--out", default="outputs/pipeline_eval/offline_chain.json")
    p.add_argument("--frames", type=int, default=16000)
    args = p.parse_args()
    dev = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.3)
    ck = torch.load(args.measurer, map_location=dev, weights_only=False)
    mnet = MeasureNet(dim=ck["args"]["dim"], depth=ck["args"]["depth"]).to(dev).eval()
    mnet.load_state_dict(ck["model"])
    snet = EdgeSelector().to(dev).eval()
    snet.load_state_dict(torch.load(args.selector, map_location=dev, weights_only=False)["model"])
    va = Split(args.val)
    low = {k: np.load(os.path.join(args.val, f"{k}.npy"), mmap_mode="r")
           for k in ("low_rgb", "low_depth", "patch_count")}
    budgets = [("top", 1, None), ("top", 2, None), ("top", 4, None), ("top", 8, None),
               ("tau", None, 0.8), ("tau", None, 0.9), ("tau", None, 0.95), ("tau", None, 0.99)]
    gen = torch.Generator(device=dev)
    rows = {f"{m}{k if m == 'top' else t}_{pr}": [] for m, k, t in budgets
            for pr in ("prior", "noprior")}
    n0 = 0
    for b in loader(va, 512, False, 0):
        if n0 >= args.frames:
            break
        B = len(b["uv"])
        sl = slice(n0, n0 + B)
        n0 += B
        rgb, dep, msk, idx = candidates(b, dev)
        cnt_all = torch.from_numpy(np.asarray(low["patch_count"][sl]).astype(np.float32)).to(dev)
        lr = torch.from_numpy(np.asarray(low["low_rgb"][sl])).to(dev)
        ld = torch.from_numpy(np.asarray(low["low_depth"][sl]).astype(np.int32)).to(dev)
        uv = b["uv"].to(dev).float()
        zgt = b["depth"][:, 0].to(dev).float()
        vis = b["visible"].to(dev) & (cnt_all.sum(1) >= 2)
        gc = uvz_to_camera(uv, zgt)
        for pr in ("prior", "noprior"):
            gen.manual_seed(n0)
            prior = make_prior(uv, gen, dev, p_none=0.0, p_wrong=0.0) if pr == "prior" else None
            logits = snet(low_input(lr, ld, prior))
            for m, k, t in budgets:
                sel, w, H, pa = choose_patches(logits, m, k=k or 4, tau=t or 0.95)
                K = torch.tensor([len(s) for s in sel], device=dev)
                chosen = torch.zeros(B, 196, dtype=torch.bool, device=dev)
                for i, s in enumerate(sel):
                    chosen[i, s] = True
                cover = (cnt_all * chosen).sum(1) / cnt_all.sum(1).clamp_min(1)
                # feed the chosen patches that exist among the 33 stored candidates
                have = torch.gather(chosen, 1, idx)                     # (B, 33)
                kk = have.sum(1)
                order = torch.argsort(have.float(), 1, descending=True)
                kmax = max(int(kk.max()), 1)
                o = order[:, :kmax]
                g = lambda x: torch.gather(x, 1, o.view(*o.shape, *([1] * (x.dim() - 2))).expand(
                    -1, -1, *x.shape[2:]))
                pix, z = patch_input(g(rgb), g(dep))
                valid = torch.arange(kmax, device=dev)[None] < kk[:, None]
                valid[:, 0] |= kk == 0                     # keep the net well-defined
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = mnet(pix, z, torch.gather(idx, 1, o), valid)
                found = (torch.sigmoid(out["found_logit"]) > 0.5) & (kk > 0)
                e3 = (uvz_to_camera(out["uv"], out["z"]) - gc).norm(dim=-1)
                name = f"{m}{k if m == 'top' else t}_{pr}"
                rows[name].append(torch.stack((vis.float(), K.float(), cover, found.float(),
                                               e3, H, pa), 1).cpu())
    res = {}
    edges = np.array([0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 9])
    for name, r in rows.items():
        a = torch.cat(r).numpy()
        v = a[:, 0] > 0.5
        ok = v & (a[:, 3] > 0.5)
        e = a[ok, 4] * 1000
        res[name] = {
            "K_visible": float(a[v, 1].mean()), "bytes": float(a[v, 1].mean() * 1281),
            "cover": float(a[v, 2].mean()), "full_cover": float((a[v, 2] > 0.999).mean()),
            "found": float(a[v, 3].mean()), "e3d_mm_med": float(np.median(e)),
            "e3d_mm_mean": float(e.mean()), "e3d_mm_p90": float(np.percentile(e, 90)),
            "by_entropy": [],
        }
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = v & (a[:, 5] >= lo) & (a[:, 5] < hi)
            so = s & (a[:, 3] > 0.5)
            if s.sum() >= 30:
                res[name]["by_entropy"].append({
                    "H": [float(lo), float(hi)], "share": float(s.sum() / v.sum()),
                    "K": float(a[s, 1].mean()), "cover": float(a[s, 2].mean()),
                    "e3d_mm_med": float(np.median(a[so, 4]) * 1000) if so.sum() else None})
        print(f"{name:16s} K {res[name]['K_visible']:5.2f}  cover {res[name]['cover']:.4f}  "
              f"full {res[name]['full_cover']:.3f}  found {res[name]['found']:.3f}  "
              f"3D med {res[name]['e3d_mm_med']:.1f} mean {res[name]['e3d_mm_mean']:.1f} "
              f"p90 {res[name]['e3d_mm_p90']:.1f} mm", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print("->", args.out)


if __name__ == "__main__":
    main()
