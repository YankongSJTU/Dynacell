#!/usr/bin/env python
"""step_f13_external_sota.py -- Extract frozen features from 3 major open-source pretrained vision/video
foundation models (86M params each, ~10x larger than our 8.1M biophysical 4-D MAE) under the EXACT SAME
strict zero-future-frame & appearance-only protocols:
  1) facebook/dinov2-base     (86M, 2D self-supervised ViT, CLS token, 224x224 F0 plane)
  2) facebook/vit-mae-base    (86M, 2D ImageNet MAE, mask_ratio=0.0, mean patch+CLS, 224x224 F0 plane)
  3) MCG-NJU/videomae-base    (86M, 3D Kinetics-400 VideoMAE, 16x224x224 F0 clips:
                               - strict <=48h clip uniformly resampled to 16 frames from <=48h ONLY
                               - per-tubelet 2-frame clip [f0]*8 + [f1]*8 preserving 2-frame motion with zero future leakage)

Saves extracted features to work/f13/ext_feats/<name>.npz so step_f13_stats.py can compute unified
nested-CV readouts, 2,000x embryo-clustered bootstrap 95% CIs, DeLong AUC tests, and permutation p-values.
"""
import os
import sys
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, Dinov2Model, VideoMAEModel, ViTMAEConfig, ViTMAEModel

sys.stdout.reconfigure(encoding="utf-8")
PROJ = os.environ.get("F1D_PROJ") or os.path.expanduser("~/projects/4dcell")
WORK12 = os.path.join(PROJ, "work", "f12")
WORK12C = os.path.join(PROJ, "work", "f12c")
OUTD = os.path.join(PROJ, "work", "f13", "ext_feats")
HF_CACHE = os.path.join(PROJ, "work", "hf_cache")

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
C, T, S, TP, NT = 7, 48, 128, 2, 24


def norm_rgb_224(gray_u8_batch, dev):
    """gray_u8_batch: (B, H, W) uint8 numpy or tensor -> (B, 3, 224, 224) ImageNet-normalised float32 on dev."""
    x = torch.as_tensor(gray_u8_batch, device=dev, dtype=torch.float32).div_(255.0)
    x = x.unsqueeze(1)                                                     # (B, 1, H, W)
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
    x = x.expand(-1, 3, -1, -1)
    mean = IMAGENET_MEAN.to(dev)
    std = IMAGENET_STD.to(dev)
    return (x - mean) / std


def extract_2d_model(name, model, x_nantes_f0, hours, x_ooc, dev):
    """Extract per-tubelet (2-frame mean) features on Nantes (704, 24, D) and Oocytor (466, 24, D),
    plus strict <=48h mean feature on Nantes (704, D) using ONLY frames <=48h."""
    t0 = time.time()
    model.eval()
    t_tok = np.arange(NT) * TP
    early48 = np.isfinite(hours[:, t_tok]) & (hours[:, t_tok] <= 48.0)
    early48[:, 0] = True

    def run_frames(frames_u8):
        """(M, 128, 128) uint8 -> (M, D) float32 CPU"""
        outs = []
        bs = 64
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, len(frames_u8), bs):
                inp = norm_rgb_224(frames_u8[s:s + bs], dev)
                h = model(pixel_values=inp).last_hidden_state              # (b, 1+patches, D)
                if "dinov2" in name:
                    feat = h[:, 0]                                         # CLS token
                else:
                    feat = h[:, 1:].mean(dim=1)                            # ViT-MAE mean patch token (standard linear probe)
                outs.append(feat.float().cpu())
        return torch.cat(outs, dim=0)

    # 1. Nantes F0: (704, 48, 128, 128)
    N_n = x_nantes_f0.shape[0]
    n_tok = []
    for i in range(N_n):
        f48 = run_frames(x_nantes_f0[i])                                   # (48, D)
        n_tok.append(f48.view(NT, TP, -1).mean(1))                         # (24, D)
        if (i + 1) % 200 == 0 or i + 1 == N_n:
            print(f"  [{name}] Nantes {i+1}/{N_n} ({time.time()-t0:.0f}s)", flush=True)
    n_tok = torch.stack(n_tok, dim=0)                                      # (704, 24, D)
    # Strict <=48h mean (each frame encoded completely independently -> zero future leakage by construction!)
    w48 = torch.as_tensor(early48, dtype=torch.float32)
    n_s48 = (n_tok * w48[:, :, None]).sum(1) / w48.sum(1, keepdim=True)    # (704, D)

    # 2. Oocytor: (466, 48, 128, 128)
    N_o = x_ooc.shape[0]
    o_tok = []
    for i in range(N_o):
        f48 = run_frames(x_ooc[i])
        o_tok.append(f48.view(NT, TP, -1).mean(1))
        if (i + 1) % 200 == 0 or i + 1 == N_o:
            print(f"  [{name}] Oocytor {i+1}/{N_o} ({time.time()-t0:.0f}s)", flush=True)
    o_tok = torch.stack(o_tok, dim=0)                                      # (466, 24, D)
    return n_tok.numpy().astype(np.float16), n_s48.numpy().astype(np.float32), o_tok.numpy().astype(np.float16)


def extract_videomae(model, x_nantes_f0, hours, x_ooc, dev):
    """Extract VideoMAE-base (16-frame 3D ViT, 86M) features:
      - Nantes strict <=48h (704, 768): uniformly resample 16 frames strictly from frames <= 48 h ONLY
      - Nantes per-tubelet (704, 24, 768) & Oocytor per-tubelet (466, 24, 768):
          2-frame tubelet [f0, f1] expanded to 16-frame step clip [f0]*8 + [f1]*8 -> preserves genuine
          2-frame motion jump for VideoMAE 3D tubelets with ZERO future/full-video leakage!"""
    t0 = time.time()
    model.eval()
    mean = IMAGENET_MEAN.to(dev).view(1, 1, 3, 1, 1)
    std = IMAGENET_STD.to(dev).view(1, 1, 3, 1, 1)

    def run_clips(clips_u8):
        """clips_u8: (B, 16, 128, 128) uint8 -> (B, 768) float32 CPU"""
        B = clips_u8.shape[0]
        x = torch.as_tensor(clips_u8, device=dev, dtype=torch.float32).div_(255.0)
        x = F.interpolate(x.view(B * 16, 1, S, S), size=(224, 224), mode="bilinear", align_corners=False)
        x = x.view(B, 16, 1, 224, 224).expand(-1, -1, 3, -1, -1)
        x = (x - mean) / std
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(pixel_values=x).last_hidden_state                    # (B, n_tok, 768)
            return h.mean(dim=1).float().cpu()

    # 1. Nantes strict <=48h 16-frame clips
    N_n = x_nantes_f0.shape[0]
    s48_clips = np.empty((N_n, 16, S, S), dtype=np.uint8)
    for i in range(N_n):
        ok = np.where(np.isfinite(hours[i]) & (hours[i] <= 48.0))[0]
        if len(ok) == 0:
            ok = np.array([0])
        sel = ok[np.round(np.linspace(0, len(ok) - 1, 16)).astype(int)]
        s48_clips[i] = x_nantes_f0[i, sel]
    n_s48 = torch.cat([run_clips(s48_clips[s:s + 16]) for s in range(0, N_n, 16)], dim=0)
    print(f"  [videomae_base] Nantes strict48 done ({time.time()-t0:.0f}s)", flush=True)

    # 2. Per-tubelet 2-frame clips for Nantes (704 x 24) & Oocytor (466 x 24)
    def run_all_tubelets(x_u8, label):
        N = x_u8.shape[0]
        out = np.empty((N, NT, 768), dtype=np.float16)
        for i in range(N):
            # Build 24 clips of 16 frames: [f_{2t}]*8 + [f_{2t+1}]*8
            f0 = np.repeat(x_u8[i, 0::2, None], 8, axis=1)                 # (24, 8, 128, 128)
            f1 = np.repeat(x_u8[i, 1::2, None], 8, axis=1)
            clips = np.concatenate([f0, f1], axis=1)                       # (24, 16, 128, 128)
            z = torch.cat([run_clips(clips[:12]), run_clips(clips[12:])], dim=0)
            out[i] = z.numpy().astype(np.float16)
            if (i + 1) % 150 == 0 or i + 1 == N:
                print(f"  [videomae_base] {label} {i+1}/{N} ({time.time()-t0:.0f}s)", flush=True)
        return out

    n_tok = run_all_tubelets(x_nantes_f0, "Nantes")
    o_tok = run_all_tubelets(x_ooc, "Oocytor")
    return n_tok, n_s48.numpy().astype(np.float32), o_tok


def main():
    os.makedirs(OUTD, exist_ok=True)
    os.makedirs(HF_CACHE, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta = dict(np.load(os.path.join(WORK12, "meta.npz")))
    N_n = len(meta["vids"])
    x_mm = np.memmap(os.path.join(WORK12, "x128.npy"), dtype=np.uint8, mode="r", shape=(N_n, C, T, S, S))
    x_nantes_f0 = np.array(x_mm[:, 3], dtype=np.uint8)                     # (704, 48, 128, 128) central F0 plane
    hours = meta["hours"].astype(np.float32)

    Z_ooc = np.load(os.path.join(WORK12C, "oocytor48.npz"))
    x_ooc = Z_ooc["x"]                                                     # (466, 48, 128, 128)
    print(f"[ext-sota] loaded Nantes F0 {x_nantes_f0.shape} & Oocytor {x_ooc.shape} on {dev}", flush=True)

    # 1) DINOv2-base (86M)
    p1 = os.path.join(OUTD, "dinov2_base.npz")
    if not os.path.exists(p1):
        print("[ext-sota] loading facebook/dinov2-base ...", flush=True)
        m1 = Dinov2Model.from_pretrained("facebook/dinov2-base", cache_dir=HF_CACHE).to(dev)
        n_par = round(sum(p.numel() for p in m1.parameters()) / 1e6, 1)
        nt, ns, ot = extract_2d_model("dinov2_base", m1, x_nantes_f0, hours, x_ooc, dev)
        np.savez_compressed(p1, nantes_tok=nt, nantes_s48=ns, ooc_tok=ot, n_params_m=n_par)
        del m1
        torch.cuda.empty_cache()
        print(f"[ext-sota] saved {p1} ({n_par}M params)", flush=True)

    # 2) ViT-MAE-base (86M, mask_ratio=0.0!)
    p2 = os.path.join(OUTD, "vit_mae_base.npz")
    if not os.path.exists(p2):
        print("[ext-sota] loading facebook/vit-mae-base (mask_ratio=0.0) ...", flush=True)
        cfg2 = ViTMAEConfig.from_pretrained("facebook/vit-mae-base", cache_dir=HF_CACHE)
        cfg2.mask_ratio = 0.0                                              # CRITICAL: disable 75% masking at eval!
        m2 = ViTMAEModel.from_pretrained("facebook/vit-mae-base", config=cfg2, cache_dir=HF_CACHE).to(dev)
        n_par = round(sum(p.numel() for p in m2.parameters()) / 1e6, 1)
        nt, ns, ot = extract_2d_model("vit_mae_base", m2, x_nantes_f0, hours, x_ooc, dev)
        np.savez_compressed(p2, nantes_tok=nt, nantes_s48=ns, ooc_tok=ot, n_params_m=n_par)
        del m2
        torch.cuda.empty_cache()
        print(f"[ext-sota] saved {p2} ({n_par}M params)", flush=True)

    # 3) VideoMAE-base (86M)
    p3 = os.path.join(OUTD, "videomae_base.npz")
    if not os.path.exists(p3):
        print("[ext-sota] loading MCG-NJU/videomae-base ...", flush=True)
        m3 = VideoMAEModel.from_pretrained("MCG-NJU/videomae-base", cache_dir=HF_CACHE).to(dev)
        n_par = round(sum(p.numel() for p in m3.parameters()) / 1e6, 1)
        nt, ns, ot = extract_videomae(m3, x_nantes_f0, hours, x_ooc, dev)
        np.savez_compressed(p3, nantes_tok=nt, nantes_s48=ns, ooc_tok=ot, n_params_m=n_par)
        del m3
        torch.cuda.empty_cache()
        print(f"[ext-sota] saved {p3} ({n_par}M params)", flush=True)

    print("[ext-sota] ALL 3 EXTERNAL SOTA MODELS EXTRACTED.", flush=True)


if __name__ == "__main__":
    main()
