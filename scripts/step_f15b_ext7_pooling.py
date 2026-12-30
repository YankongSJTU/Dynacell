#!/usr/bin/env python
"""step_f15b_ext7_pooling.py -- experiment B of the expert review: multi-plane feature pooling for the
86M external foundation models (DINOv2-base, ViT-MAE-base, VideoMAE-base).

The F13 comparison fed the 86M models only the central F0 plane, whereas PhysTubeMAE sees all 7 focal
planes. Here every external model is run on all 7 planes and the per-plane features are stored so the
unified evaluation can build mean- / max-pooled (and single-plane) variants under exactly the same
zero-future-frame protocol.

Outputs work/f15/ext7/:
  dinov2_base_planes.npz / vit_mae_base_planes.npz : frames (704, 7, 48, 768) float16  (per-frame, per-plane)
  videomae_base_planes.npz : tubelet (704, 7, 24, 768) float16  (2-frame tubelet clips [f0]*8+[f1]*8 per plane)
                            sH (704, 7, 5, 768) float32 (16-frame clips resampled from frames <= H, H in
                            {24,36,48,60,72}, per plane)
Run on a GPU node: python -I scripts/step_f15b_ext7_pooling.py [--limit N] [--models a,b,c]
"""
import argparse
import os
import sys
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import numpy as np
import torch
import torch.nn.functional as F
from transformers import Dinov2Model, VideoMAEModel, ViTMAEConfig, ViTMAEModel

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
WORK12 = os.path.join(PROJ, "work", "f12")
OUTD = os.path.join(PROJ, "work", "f15", "ext7")
HF_CACHE = os.path.join(PROJ, "work", "hf_cache")
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
C, T, S, TP, NT = 7, 48, 128, 2, 24
HORIZONS = [24.0, 36.0, 48.0, 60.0, 72.0]


def norm_rgb_224(gray_u8_batch, dev):
    x = torch.as_tensor(gray_u8_batch, device=dev, dtype=torch.float32).div_(255.0).unsqueeze(1)
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
    return (x - IMAGENET_MEAN.to(dev)) / IMAGENET_STD.to(dev)


def run_2d(name, model, frames_u8, dev, bs=64):
    outs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(frames_u8), bs):
            h = model(pixel_values=norm_rgb_224(frames_u8[s:s + bs], dev)).last_hidden_state
            outs.append((h[:, 0] if "dinov2" in name else h[:, 1:].mean(dim=1)).float().cpu())
    return torch.cat(outs, dim=0)


def run_videomae(model, clips_u8, dev, bs=32):
    mean = IMAGENET_MEAN.to(dev).view(1, 1, 3, 1, 1)
    std = IMAGENET_STD.to(dev).view(1, 1, 3, 1, 1)
    outs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(clips_u8), bs):
            cb = np.ascontiguousarray(clips_u8[s:s + bs])
            B = cb.shape[0]
            x = torch.as_tensor(cb, device=dev, dtype=torch.float32).div_(255.0)
            x = F.interpolate(x.view(B * 16, 1, S, S), size=(224, 224), mode="bilinear", align_corners=False)
            x = ((x.view(B, 16, 1, 224, 224).expand(-1, -1, 3, -1, -1) - mean) / std)
            outs.append(model(pixel_values=x).last_hidden_state.mean(dim=1).float().cpu())
    return torch.cat(outs, dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--models", default="dinov2_base,vit_mae_base,videomae_base")
    a = ap.parse_args()
    os.makedirs(OUTD, exist_ok=True)
    dev = torch.device("cuda")
    meta = dict(np.load(os.path.join(WORK12, "meta.npz")))
    N = len(meta["vids"])
    hours = meta["hours"].astype(np.float32)
    x_mm = np.memmap(os.path.join(WORK12, "x128.npy"), dtype=np.uint8, mode="r", shape=(N, C, T, S, S))
    if a.limit:
        N = min(N, a.limit)
        x_mm = x_mm[:N]
        hours = hours[:N]
    t_tok = np.arange(NT) * TP
    print(f"[ext7] {N} embryos on {dev}", flush=True)
    want = set(a.models.split(","))

    if "dinov2_base" in want or "vit_mae_base" in want:
        for name in ("dinov2_base", "vit_mae_base"):
            if name not in want:
                continue
            p = os.path.join(OUTD, f"{name}_planes.npz")
            if os.path.exists(p):
                print(f"[ext7] {name} exists, skip", flush=True)
                continue
            t0 = time.time()
            if name == "dinov2_base":
                model = Dinov2Model.from_pretrained("facebook/dinov2-base", cache_dir=HF_CACHE).to(dev).eval()
            else:
                cfg = ViTMAEConfig.from_pretrained("facebook/vit-mae-base", cache_dir=HF_CACHE)
                cfg.mask_ratio = 0.0
                model = ViTMAEModel.from_pretrained("facebook/vit-mae-base", config=cfg, cache_dir=HF_CACHE).to(dev).eval()
            D = model.config.hidden_size
            feats = np.zeros((N, C, T, D), np.float16)
            for k in range(C):
                for s in range(0, N, 8):                                   # 8 embryos x 48 frames = 384 frames per block
                    fr = np.asarray(x_mm[s:s + 8, k]).reshape(-1, S, S)
                    feats[s:s + 8, k] = run_2d(name, model, fr, dev).view(-1, T, D).numpy().astype(np.float16)
                print(f"  [{name}] plane {k}/7 done ({time.time() - t0:.0f}s)", flush=True)
            np.savez_compressed(p, frames=feats, n_params_m=round(sum(q.numel() for q in model.parameters()) / 1e6, 1))
            del model
            torch.cuda.empty_cache()
            print(f"[ext7] saved {p} ({time.time() - t0:.0f}s)", flush=True)

    if "videomae_base" in want:
        p = os.path.join(OUTD, "videomae_base_planes.npz")
        if not os.path.exists(p):
            t0 = time.time()
            model = VideoMAEModel.from_pretrained("MCG-NJU/videomae-base", cache_dir=HF_CACHE).to(dev).eval()
            D = model.config.hidden_size
            tub = np.zeros((N, C, NT, D), np.float16)
            sH = np.zeros((N, C, len(HORIZONS), D), np.float32)
            for k in range(C):
                # (a) 2-frame tubelet clips per plane
                for s in range(0, N, 32):
                    xb = np.asarray(x_mm[s:s + 32, k])                        # (b, 48, 128, 128)
                    b = xb.shape[0]
                    f0 = np.repeat(xb[:, 0::2, None], 8, axis=2)
                    f1 = np.repeat(xb[:, 1::2, None], 8, axis=2)
                    clips = np.concatenate([f0, f1], axis=2).reshape(b * NT, 16, S, S)
                    tub[s:s + b, k] = run_videomae(model, clips, dev).view(b, NT, D).numpy().astype(np.float16)
                # (b) strict <= H 16-frame clips per plane
                for hi, H in enumerate(HORIZONS):
                    clips = np.empty((N, 16, S, S), np.uint8)
                    for i in range(N):
                        ok = np.where(np.isfinite(hours[i]) & (hours[i] <= H))[0]
                        if len(ok) == 0:
                            ok = np.array([0])
                        sel = ok[np.round(np.linspace(0, len(ok) - 1, 16)).astype(int)]
                        clips[i] = x_mm[i, k, sel]
                    sH[:, k, hi] = run_videomae(model, clips, dev).numpy()
                print(f"  [videomae_base] plane {k}/7 done ({time.time() - t0:.0f}s)", flush=True)
            np.savez_compressed(p, tubelet=tub, sH=sH, horizons=np.array(HORIZONS),
                                n_params_m=round(sum(q.numel() for q in model.parameters()) / 1e6, 1))
            print(f"[ext7] saved {p} ({time.time() - t0:.0f}s)", flush=True)
    print("EXT7-ALL-DONE", flush=True)


if __name__ == "__main__":
    main()
