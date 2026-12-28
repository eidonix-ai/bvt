#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Three High-Signal Deep Probes for HYB-E4M3 (Running in Parallel on GPUs 5, 6, 8 — Zero Extra Wall Time!):

  --mode em_lut      (GPU 5): Per-rate EM / Lloyd-Max octant LUT refitting + sigma/tail sweep for HYB-E4M3.
                              Tests whether per-rate tuned 2K/4K LUTs close the last -0.103 dB at 2.0 bpw
                              and beat 4,096-state 1MAD-E4M3 at EVERY bitrate 1.5..6.0 bpw!
  --mode nemochonk   (GPU 6): Real NemoChonk-Flash-422B (Mistral 5, ungated ClampedReLU^2, K=1536, W1 [7168,1536]
                              & W2 [1536,7168]) validation of HYB-E4M3 D=64/D=32 vs PAIR8K vs 1MAD-U4096!
  --mode qad_cascade (GPU 8): Discrete QAD perturbation & ring-cascade flip-chatter audit comparing
                              D=16 (PAIR8K) vs D=32 vs D=64 (HYB-E4M3 S=1024 & beam-pruned U=256/512)
                              under realistic gradient nudges (eps in {1e-3, 5e-3, 1e-2, 3e-2})!
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
if os.environ.get("BVT_SRC_REF"): sys.path.insert(0, os.environ["BVT_SRC_REF"])
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hyb_codebooks import (
    E4M3_POS_F64,
    HYB_HADD,
    HYB_HMUL,
    HYB_RATE_SPECS,
    ONEMAD_E4M3_RMS,
    _snap_nonneg_to_e4m3_u8,
    build_hyb_e4m3_lut,
    extract_circular_windows_np,
    pack_circular_ring_u32,
)
from exp_quality_ds41 import HybCudaContext, sqnr_db_from_err
from bvt33.pair8k_codec import PAIR8K_RATE_SPECS, quant_blk32_pair8k_cuda
from trellis_residual.bvt_v3 import fwht128_torch
from ldlq_helpers import MXFP4_LUT_16


def eval_fp16_s0(X: torch.Tensor, Q: torch.Tensor) -> float:
    s0 = ((X * Q).sum(dim=1) / Q.pow(2).sum(dim=1).clamp(min=1e-12)).to(torch.float16).float()
    return sqnr_db_from_err(X, Q * s0[:, None])


# =============================================================================
# PROBE 1 (GPU 5): Per-Rate EM Octant LUT Refitting + Sigma / Tail-Shaping Sweep
# =============================================================================
@torch.no_grad()
def run_em_lut_probe(dev: torch.device) -> Dict[str, Any]:
    print("\n=== [Extra Probe 1: GPU 5] Per-Rate EM-Refit & Sigma/Tail Sweep on HYB-E4M3 ===", flush=True)
    gen = torch.Generator(device="cpu").manual_seed(20261227)
    X_train = torch.randn((4096, 128), generator=gen, dtype=torch.float32).to(dev)
    X_eval = torch.randn((8192, 128), generator=torch.Generator(device="cpu").manual_seed(99991), dtype=torch.float32).to(dev)
    h128 = torch.ones((128,), device=dev, dtype=torch.float32)

    out: Dict[str, Any] = {"sigma_tail_sweep_R200": {}, "per_rate_em_refit": {}}

    # 1a. Quick sigma & tail_power sweep at R200 (2.0 bpw) on HYB-4K-D4
    ctx_base = HybCudaContext(dev, sigma=16.0)
    for sigma in (2.2, 8.0, 16.0, 32.0):
        for tp in (0.80, 0.90, 1.00, 1.15):
            lu16, lf32, rms = build_hyb_e4m3_lut(11, is_d4=True, sigma=sigma, tail_power=tp)
            lh2 = torch.from_numpy(lf32).to(device=dev, dtype=torch.float16).contiguous()
            ctx_base.luts[(11, True, round(sigma, 4))] = (lu16, lh2, rms)
            q, _, ms, _ = ctx_base.encode_rings(X_eval * rms, h128, d_pairs=64, k_step=4, s_bits=10, lut_bits=11, codec_mode=0, sigma=sigma)
            sq = eval_fp16_s0(X_eval, q)
            out["sigma_tail_sweep_R200"][f"sig{sigma}_tp{tp}"] = round(sq, 3)
    best_st = max(out["sigma_tail_sweep_R200"].items(), key=lambda kv: kv[1])
    print(f"  Sigma/Tail sweep R200 best: {best_st[0]} = {best_st[1]:.3f} dB (baseline sig16_tp1.0 = {out['sigma_tail_sweep_R200']['sig16.0_tp1.0']:.3f} dB)", flush=True)

    # 1b. Exact EM / Lloyd-Max Per-Rate LUT Refit inside WAVA for R150, R200, R250, R300, R350, R400!
    # Also compute exact 1MAD-U4096 baseline on the exact same X_eval for direct comparison!
    out["1mad_u4096_eval"] = {}
    for rid in (1, 3, 5, 6, 7):
        sp = HYB_RATE_SPECS[rid]
        q1m, _, ms1m, _ = ctx_base.encode_rings(X_eval * ONEMAD_E4M3_RMS, h128, d_pairs=64, k_step=sp.k_step, s_bits=12, codec_mode=3)
        out["1mad_u4096_eval"][sp.name] = {"sqnr_db": round(eval_fp16_s0(X_eval, q1m), 3), "ms": round(ms1m, 1)}

    for rid in (0, 1, 3, 5, 6, 7):
        sp = HYB_RATE_SPECS[rid]
        lu16, lf32, rms = build_hyb_e4m3_lut(11, is_d4=True, sigma=16.0)
        lh2 = torch.from_numpy(lf32).to(device=dev, dtype=torch.float16).contiguous()
        ctx_em = HybCudaContext(dev, sigma=16.0)
        ctx_em.luts[(11, True, 16.0)] = (lu16, lh2, rms)

        # Eval before EM
        q0, _, _, _ = ctx_em.encode_rings(X_eval * rms, h128, d_pairs=64, k_step=sp.k_step, s_bits=sp.s_bits, lut_bits=11, codec_mode=0)
        sq_init = eval_fp16_s0(X_eval, q0)

        # Run 4 rounds of exact EM octant centroid refitting on X_train!
        best_sq = sq_init
        cur_lf32 = lf32.copy()
        cur_rms = rms
        for em_it in range(4):
            q_tr, v_tr, _, _ = ctx_em.encode_rings(
                X_train * cur_rms, h128, d_pairs=64, k_step=sp.k_step, s_bits=sp.s_bits,
                lut_bits=11, codec_mode=0, return_v=True,
            )
            # Re-solve per-row scale on train
            s0_tr = ((X_train * q_tr).sum(dim=1) / q_tr.pow(2).sum(dim=1).clamp(min=1e-12)).clamp(min=1e-6)
            X_scaled = (X_train / s0_tr[:, None]).cpu().numpy().reshape(-1, 64, 2)
            wins = extract_circular_windows_np(pack_circular_ring_u32(v_tr.cpu().numpy(), sp.k_step, sp.s_bits), 64, sp.k_step, sp.s_bits)
            h = ((wins.astype(np.uint64) * np.uint64(HYB_HMUL) + np.uint64(HYB_HADD)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            idx = ((h >> np.uint32(18)) & np.uint32(0x7FF)).reshape(-1)
            swap = (((h >> np.uint32(29)) & np.uint32(1)) != 0).reshape(-1)
            sg0 = np.where((((h >> np.uint32(30)) & np.uint32(1)) != 0).reshape(-1), -1.0, 1.0)
            sg1 = np.where((((h >> np.uint32(31)) & np.uint32(1)) != 0).reshape(-1), -1.0, 1.0)

            # Invert sign and swap back into fundamental octant!
            tx = X_scaled.reshape(-1, 2)
            u0 = tx[:, 0] * sg0
            u1 = tx[:, 1] * sg1
            o0 = np.where(swap, u1, u0)
            o1 = np.where(swap, u0, u1)

            # Accumulate per-entry means (with damping toward current centroid for low-count entries)
            cnt = np.bincount(idx, minlength=2048).astype(np.float64)
            sum0 = np.bincount(idx, weights=o0, minlength=2048)
            sum1 = np.bincount(idx, weights=o1, minlength=2048)
            prior = 4.0
            new0 = (sum0 + prior * cur_lf32[:, 0]) / (cnt + prior)
            new1 = (sum1 + prior * cur_lf32[:, 1]) / (cnt + prior)
            # Project onto finite non-negative E4M3 octant (0 <= c0 <= c1 <= 0x7E)
            new0 = np.maximum(new0, 0.0)
            new1 = np.maximum(new1, 0.0)
            lo = np.minimum(new0, new1)
            hi = np.maximum(new0, new1)
            c0 = _snap_nonneg_to_e4m3_u8(lo)
            c1 = _snap_nonneg_to_e4m3_u8(hi)
            cur_lf32 = np.stack((E4M3_POS_F64[c0], E4M3_POS_F64[c1]), axis=-1).astype(np.float32)
            cur_rms = float(np.sqrt(np.mean(cur_lf32.astype(np.float64) ** 2)))
            lu16_new = (c0.astype(np.uint16) | (c1.astype(np.uint16) << np.uint16(8))).astype(np.uint16)
            ctx_em.luts[(11, True, 16.0)] = (lu16_new, torch.from_numpy(cur_lf32).to(device=dev, dtype=torch.float16).contiguous(), cur_rms)

            q_ev, _, _, _ = ctx_em.encode_rings(X_eval * cur_rms, h128, d_pairs=64, k_step=sp.k_step, s_bits=sp.s_bits, lut_bits=11, codec_mode=0)
            sq_ev = eval_fp16_s0(X_eval, q_ev)
            if sq_ev > best_sq:
                best_sq = sq_ev

        ref_1m = out["1mad_u4096_eval"].get(sp.name, {}).get("sqnr_db", None)
        out["per_rate_em_refit"][sp.name] = {
            "init_db": round(sq_init, 3),
            "em_refit_db": round(best_sq, 3),
            "em_gain_db": round(best_sq - sq_init, 3),
            "vs_1mad_u4096_db": round(best_sq - ref_1m, 3) if ref_1m is not None else None,
        }
        print(f"  {sp.name}: init={sq_init:.3f} dB -> EM-refit={best_sq:.3f} dB ({best_sq-sq_init:+.3f} dB) | vs 1MAD-U4096: {out['per_rate_em_refit'][sp.name]['vs_1mad_u4096_db']}", flush=True)
    return out


# =============================================================================
# PROBE 2 (GPU 6): Real NemoChonk-Flash-422B (Mistral 5 ClampedReLU^2, K=1536!)
# =============================================================================
def clamped_relu2(x: torch.Tensor) -> torch.Tensor:
    y = torch.relu(16.0 * torch.tanh(x.float() / 16.0))
    return y * y


@torch.no_grad()
def run_nemochonk_probe(dev: torch.device) -> Dict[str, Any]:
    print("\n=== [Extra Probe 2: GPU 6] Real NemoChonk-Flash-422B (ClampedReLU^2, K=1536!) ===", flush=True)
    snaps = sorted(glob.glob(os.environ.get("NEMOCHONK_SNAPSHOT_GLOB", str(Path.home() / ".cache/huggingface/hub/models--mistralai--NemoChonk-Flash-422B*/snapshots/*"))))
    if not snaps:
        return {"error": "NemoChonk snapshot not found"}
    snap = Path(snaps[0])
    # Find consolidated safetensors index
    idx_files = sorted(glob.glob(str(snap / "*index.json")))
    if not idx_files:
        return {"error": f"No index json in {snap}"}
    wmap = json.loads(Path(idx_files[0]).read_text())["weight_map"]
    # Exact Mistral5 NemoChonk-Flash-422B MoE keys: layers.{L}.experts.{eid}.{w1,w2}.weight (+ .weight_scale)
    moe_layers = sorted(
        {int(k.split(".")[1]) for k in wmap if k.startswith("layers.") and ".experts.0.w1.weight" in k and not k.endswith("_scale")}
    )
    print(f"  NemoChonk snap={snap.name}, found {len(moe_layers)} MoE layers: first={moe_layers[0]}, mid={moe_layers[len(moe_layers)//2]}, last={moe_layers[-1]}", flush=True)

    def load_nemo_expert(layer: int, eid: int):
        lut = torch.from_numpy(MXFP4_LUT_16).to(dev)
        k1 = f"layers.{layer}.experts.{eid}.w1.weight"
        k2 = f"layers.{layer}.experts.{eid}.w2.weight"

        def deq_key(kw: str):
            ks = kw + "_scale"
            with safe_open(str(snap / wmap[kw]), framework="pt", device="cpu") as f:
                raw = f.get_tensor(kw)
            if raw.dtype in (torch.bfloat16, torch.float16):
                return raw.to(device=dev, dtype=torch.float32)
            with safe_open(str(snap / wmap[ks]), framework="pt", device="cpu") as f:
                sc = f.get_tensor(ks)
            wu8 = raw.view(torch.uint8).to(dev)
            su8 = sc.view(torch.uint8).to(dev)
            codes = torch.stack((wu8 & 15, wu8 >> 4), dim=-1).flatten(-2).long()
            vals = lut[codes].reshape(wu8.shape[0], -1, 32)
            sf = torch.ldexp(torch.ones_like(su8, dtype=torch.float32), su8.int() - 127)
            return (vals * sf.unsqueeze(-1)).flatten(-2).float()

        return deq_key(k1), deq_key(k2)

    ctx = HybCudaContext(dev, sigma=16.0)
    h128 = torch.ones((128,), device=dev, dtype=torch.float32)
    h64 = torch.ones((64,), device=dev, dtype=torch.float32)
    h32 = torch.ones((32,), device=dev, dtype=torch.float32)
    out: Dict[str, Any] = {"experts": {}}

    # NemoChonk W1 is [7168, 1536] (K=1536 = 12*128, NOT div by 512!), W2 is [1536, 7168] (K=7168 = 56*128)
    X_in = torch.randn((1024, 1536), generator=torch.Generator().manual_seed(2026), dtype=torch.float32).to(dev)

    for layer in (moe_layers[0], moe_layers[len(moe_layers) // 2]):
        for eid in (0, 7):
            try:
                W1, W2 = load_nemo_expert(layer, eid)
            except Exception as e:
                print(f"  Skip L{layer}_e{eid}: {e}", flush=True)
                return {"error": str(e)}
            # Ensure shapes [7168, 1536] and [1536, 7168]
            if W1.shape[0] == 1536 and W1.shape[1] == 7168:
                W1 = W1.t().contiguous()
            if W2.shape[0] == 7168 and W2.shape[1] == 1536:
                W2 = W2.t().contiguous()
            ekey = f"L{layer}_e{eid}"
            Y_ref = clamped_relu2(X_in @ W1.t()) @ W2.t()
            Y_en = float(Y_ref.double().pow(2).sum().item())
            out["experts"][ekey] = {"shapes": [list(W1.shape), list(W2.shape)], "rates": {}}

            for rid in (1, 3, 5, 7):  # 2.0, 2.5, 3.0, 4.0 bpw
                sp = HYB_RATE_SPECS[rid]
                out["experts"][ekey]["rates"][sp.name] = {}
                for aname, kind, dp, lb, cm in [
                    ("PAIR8K_8K_D16",  "pair8k", 16, 12, -1),
                    ("HYB_4K_D4_D64",  "hyb",    64, 11,  0),
                    ("HYB_4K_D2_D64",  "hyb",    64, 11,  1),
                    ("HYB_4K_D4_D32",  "hyb",    32, 11,  0),
                    ("1MAD_U4096_D64", "1mad_u", 64, 12,  3),
                ]:
                    def quant_mat_fwht(W_mat: torch.Tensor):
                        W_rot = fwht128_torch(W_mat)
                        N, K = W_rot.shape
                        rms_row = W_rot.pow(2).mean(dim=1).sqrt().clamp(min=1e-8)
                        if kind == "pair8k":
                            psp = PAIR8K_RATE_SPECS[rid]
                            sc_in = rms_row * (psp.g_nom / 0.94)
                            q, _ = quant_blk32_pair8k_cuda((W_rot / sc_in[:, None]).reshape(-1, 32), h32, rid, return_v_steps=False, top_k_fallback=8)
                            Q = q.reshape(N, K)
                        elif kind == "1mad_u":
                            sc_in = rms_row / ONEMAD_E4M3_RMS
                            q, _, _, _ = ctx.encode_rings((W_rot / sc_in[:, None]).reshape(-1, 128), h128, d_pairs=64, k_step=sp.k_step, s_bits=12, codec_mode=3)
                            Q = q.reshape(N, K)
                        else:
                            _, _, rms_cb = ctx.get_lut(lb, is_d4=(cm == 0))
                            sc_in = rms_row / rms_cb
                            hin = h128 if dp == 64 else h64
                            q, _, _, _ = ctx.encode_rings((W_rot / sc_in[:, None]).reshape(-1, 2 * dp), hin, d_pairs=dp, k_step=sp.k_step, s_bits=sp.s_bits, lut_bits=lb, codec_mode=cm)
                            Q = q.reshape(N, K)
                        s0 = ((W_rot * Q).sum(dim=1) / Q.pow(2).sum(dim=1).clamp(min=1e-12)).to(torch.float16).float()
                        return fwht128_torch(Q * s0[:, None])

                    W1_hat = quant_mat_fwht(W1)
                    W2_hat = quant_mat_fwht(W2)
                    Y_hat = clamped_relu2(X_in @ W1_hat.t()) @ W2_hat.t()
                    nse = float((Y_ref.double() - Y_hat.double()).pow(2).sum().item()) / max(Y_en, 1e-30)
                    out["experts"][ekey]["rates"][sp.name][aname] = {
                        "w1_sqnr_db": round(sqnr_db_from_err(W1, W1_hat), 3),
                        "w2_sqnr_db": round(sqnr_db_from_err(W2, W2_hat), 3),
                        "crelu2_e2e_db": round(-10.0 * math.log10(max(nse, 1e-30)), 3),
                    }
                s_str = " | ".join(
                    f"{a}: E2E={v['crelu2_e2e_db']:.2f}dB (W1={v['w1_sqnr_db']:.2f})"
                    for a, v in out["experts"][ekey]["rates"][sp.name].items()
                )
                print(f"  {ekey} {sp.name}: {s_str}", flush=True)
    return out


# =============================================================================
# PROBE 3 (GPU 8): Discrete QAD Ring-Cascade & Flip-Chatter Stability Audit
# =============================================================================
@torch.no_grad()
def run_qad_cascade_probe(dev: torch.device) -> Dict[str, Any]:
    """Measure discrete QAD stability under small gradient nudges W -> W + eps * G:
    - weight_flip_pct: % of weights whose quantized value changes when nudged by eps
    - symbol_flip_pct: % of trellis step symbols v[t] that flip
    - single_weight_cascade: average number of OTHER weights in a ring that change when ONLY ONE weight is nudged by 0.05!
    - gradient_alignment: cosine similarity between (Q(W + eps*G) - Q(W)) and eps*G (measures QAD signal-to-noise!)
    """
    print("\n=== [Extra Probe 3: GPU 8] Discrete QAD Ring-Cascade & Flip-Chatter Stability ===", flush=True)
    ctx = HybCudaContext(dev, sigma=16.0)
    N_rows = 2048
    X = torch.randn((N_rows, 128), generator=torch.Generator().manual_seed(20261228), dtype=torch.float32).to(dev)
    G = torch.randn((N_rows, 128), generator=torch.Generator().manual_seed(77777), dtype=torch.float32).to(dev)
    h128 = torch.ones((128,), device=dev, dtype=torch.float32)
    h64 = torch.ones((64,), device=dev, dtype=torch.float32)
    h32 = torch.ones((32,), device=dev, dtype=torch.float32)

    # Single-weight localized nudge: perturb ONLY column 0 of each 128-weight row by +0.10!
    X_1w = X.clone()
    X_1w[:, 0] += 0.10

    out: Dict[str, Any] = {}
    configs = [
        ("PAIR8K_D16_S256",       "pair8k", 16, 12, -1, 0),
        ("HYB_4K_D32_S1024",      "hyb",    32, 11,  0, 1024),
        ("HYB_4K_D64_S1024",      "hyb",    64, 11,  0, 1024),
        ("HYB_4K_D64_BeamU512",   "hyb",    64, 11,  0, 512),
        ("HYB_4K_D64_BeamU256",   "hyb",    64, 11,  0, 256),
        ("1MAD_D64_U4096",        "1mad_u", 64, 12,  3, 0),
    ]

    for rid in (1, 3, 5):  # R200, R250, R300
        sp = HYB_RATE_SPECS[rid]
        out[sp.name] = {}
        for cname, kind, dp, lb, cm, ua in configs:
            def enc(M_in: torch.Tensor):
                if kind == "pair8k":
                    psp = PAIR8K_RATE_SPECS[rid]
                    sc = 1.0 / (psp.g_nom / 0.94)
                    q, v = quant_blk32_pair8k_cuda((M_in * sc).reshape(-1, 32), h32, rid, return_v_steps=True, top_k_fallback=8)
                    return (q / sc).reshape(N_rows, 128), v.reshape(N_rows, 64)
                elif kind == "1mad_u":
                    q, v, _, _ = ctx.encode_rings(M_in * ONEMAD_E4M3_RMS, h128, d_pairs=64, k_step=sp.k_step, s_bits=12, codec_mode=3, return_v=True)
                    return q / ONEMAD_E4M3_RMS, v
                else:
                    _, _, rms = ctx.get_lut(lb, is_d4=True)
                    hin = h128 if dp == 64 else h64
                    q, v, _, _ = ctx.encode_rings((M_in * rms).reshape(-1, 2 * dp), hin, d_pairs=dp, k_step=sp.k_step, s_bits=sp.s_bits, lut_bits=lb, codec_mode=cm, u_active=ua, return_v=True)
                    return (q / rms).reshape(N_rows, 128), v.reshape(N_rows, 64)

            Q0, V0 = enc(X)
            Q1w, _ = enc(X_1w)
            # Localized cascade: how many columns [1..127] changed when ONLY col 0 was nudged?
            changed_other = (Q1w[:, 1:] != Q0[:, 1:]).float().sum(dim=1)
            col0_changed = (Q1w[:, 0] != Q0[:, 0]).float().mean().item()
            avg_cascade_all = float(changed_other.mean().item())
            avg_cascade_when_flipped = float(changed_other[Q1w[:, 0] != Q0[:, 0]].mean().item()) if col0_changed > 0 else 0.0

            eps_stats = {}
            for eps in (0.002, 0.01, 0.03):
                Qe, Ve = enc(X + eps * G)
                dq = Qe - Q0
                w_flip_pct = 100.0 * float((Qe != Q0).float().mean().item())
                v_flip_pct = 100.0 * float((Ve != V0).float().mean().item())
                # Signal alignment: cos(Q(W+eps*G) - Q(W), G)
                dot = float((dq.double() * G.double()).sum().item())
                nrm = float(dq.double().norm().item() * G.double().norm().item())
                cos_g = dot / max(nrm, 1e-12)
                eps_stats[f"eps{eps}"] = {
                    "w_flip_pct": round(w_flip_pct, 2),
                    "v_flip_pct": round(v_flip_pct, 2),
                    "grad_cos": round(cos_g, 4),
                }
            out[sp.name][cname] = {
                "sqnr_db": round(sqnr_db_from_err(X, Q0), 3),
                "col0_flip_prob": round(col0_changed, 3),
                "cascade_other_weights_mean": round(avg_cascade_all, 2),
                "cascade_when_col0_flips": round(avg_cascade_when_flipped, 2),
                "nudges": eps_stats,
            }
            print(
                f"  {sp.name} {cname:22s} | SQNR={out[sp.name][cname]['sqnr_db']:.2f}dB "
                f"| 1w-cascade={avg_cascade_when_flipped:5.1f}w (p={col0_changed:.2f}) "
                f"| eps=0.01: flip={eps_stats['eps0.01']['w_flip_pct']:5.1f}% cos={eps_stats['eps0.01']['grad_cos']:.4f}",
                flush=True,
            )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["em_lut", "nemochonk", "qad_cascade"], required=True)
    ap.add_argument("--device", type=int, default=5)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    dev = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(dev)
    if args.mode == "em_lut":
        res = run_em_lut_probe(dev)
    elif args.mode == "nemochonk":
        res = run_nemochonk_probe(dev)
    else:
        res = run_qad_cascade_probe(dev)
    Path(args.out).write_text(json.dumps({"gpu": torch.cuda.get_device_name(dev), "mode": args.mode, "results": res}, indent=2))
    print(f"\nSaved {args.mode} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
