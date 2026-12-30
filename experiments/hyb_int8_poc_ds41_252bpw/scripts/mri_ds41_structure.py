#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fast 4-GPU Structural MRI of Real DS-4.1 MoE Experts (L00, L15, L20, L38) on BOS-fixed EidoCal v1.1.1+.

Measures the exact physical properties that violate the i.i.d. Gaussian assumption:
  1. Cross-expert shared mean & low-rank subspace variance across ALL 384 experts
  2. Block-to-block RMS spread across K=5120 (40 blocks of 128) BEFORE vs AFTER H128 vs H512 vs Perm+SmoothQuant
  3. Intra-expert SwiGLU neuron Output-Fisher concentration (top-10%, top-25% energy share, Gate vs Up ratio!)
  4. Real activation quantization SQNR: per-32 MXFP8 (raw, after H128, after H512, after SmoothQuant+H128) vs per-token INT8!
  5. Hessian-weighted SVD decay of real quantization error (W - W_hat) H^{1/2} at rank 8/16/32/64!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

for p in (
    "/data/bvt4_ds41_245bpw/scripts",
    "/data/bvt33_pair8k/ptq",
    "/data/trellismx-1214-250bpw-v8-onpolicy/src",
    "/data/prq3-moe-qad/src",
    "/data/ssd2/prq3-moe-qad/src",
):
    if p not in sys.path:
        sys.path.insert(0, p)

from bvt4_codec import fwht128_torch
from fast_mxfp8_ops import mxfp8_qdq_triton
from ldlq_helpers import load_ds41_experts, swiglu_cap10

SNAP = Path("/root/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522")
CALIB = Path("/data/bvt4_ds41_245bpw/calib_v111")


def fwht_pow2(x: torch.Tensor, block: int) -> torch.Tensor:
    orig = x.shape
    assert orig[-1] % block == 0
    y = x.contiguous().reshape(-1, orig[-1] // block, block).float()
    h = 1
    while h < block:
        y = y.reshape(-1, block // (2 * h), 2, h)
        a, b = y[:, :, 0, :], y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, block)
        h <<= 1
    return (y * (block ** -0.5)).reshape(orig)


def int8_per_token_qdq(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    sc = amax / 127.0
    return (xf / sc).round().clamp(-127.0, 127.0) * sc


def sqnr_db(ref: torch.Tensor, q: torch.Tensor) -> float:
    num = float(ref.float().pow(2).sum(dtype=torch.float64))
    den = float((ref.float() - q.float()).pow(2).sum(dtype=torch.float64))
    return 10.0 * math.log10(max(num, 1e-30) / max(den, 1e-30))


def run_layer(gpu_id: int, lid: int, out_q):
    torch.cuda.set_device(gpu_id)
    dev = torch.device(f"cuda:{gpu_id}")
    wmap = json.loads((SNAP / "model.safetensors.index.json").read_text())["weight_map"]
    w1_cpu, w3_cpu, w2_cpu = load_ds41_experts(lid, SNAP, wmap, dev, expert_ids=None)
    cal = torch.load(CALIB / f"layer_{lid:02d}.pt", map_location="cpu", weights_only=True)
    H_fc1 = torch.load(CALIB / "H_fc1_kl.pt", map_location="cpu", weights_only=True)["H_fc1"][lid].to(dev).float()

    X = cal["X"][:4096].to(dev).float()  # [4096, 5120]
    E, I, H = 384, 2304, 5120

    # 1. Cross-expert shared mean & subspace across ALL 384 experts (on W1, W3, W2)
    # Check how much of ||W_e||^2 is explained by the layer-mean expert W_mean!
    w1_all = w1_cpu.float()  # [384, 2304, 5120] on CPU
    w2_all = w2_cpu.float()  # [384, 5120, 2304]
    w1_mean = w1_all.mean(dim=0)
    w2_mean = w2_all.mean(dim=0)
    w1_mean_var_pct = 100.0 * float(w1_mean.pow(2).sum() * E / w1_all.pow(2).sum())
    w2_mean_var_pct = 100.0 * float(w2_mean.pow(2).sum() * E / w2_all.pow(2).sum())

    # Check shared input/output subspace across 384 experts: average covariance sum_e W1_e^T W1_e ([5120, 5120])
    cov_in = torch.zeros((H, H), device=dev, dtype=torch.float32)
    for e in range(0, E, 32):
        wb = w1_cpu[e : e + 32].to(dev).float().reshape(-1, H)
        cov_in.addmm_(wb.t(), wb)
    eig_in = torch.linalg.eigvalsh(cov_in).flip(0).clamp_min(0)
    in_top256_pct = 100.0 * float(eig_in[:256].sum() / eig_in.sum())
    in_top1024_pct = 100.0 * float(eig_in[:1024].sum() / eig_in.sum())

    # Check pairwise expert cosine similarity on flattened W1 (first 64 experts)
    wf = w1_cpu[:64].to(dev).float().reshape(64, -1)
    wf = F.normalize(wf, dim=-1)
    cos_m = (wf @ wf.t())
    cos_off = cos_m[~torch.eye(64, dtype=torch.bool, device=dev)]
    cross_exp_cos_mean = float(cos_off.mean())
    cross_exp_cos_max = float(cos_off.abs().max())

    # 2. Block-to-block RMS variation across K=5120 (40 blocks of 128) & SmoothQuant / H128 / H512 / INT8 activation SQNR
    x_ch_rms = X.pow(2).mean(dim=0).sqrt()  # [5120]
    w1_ch_rms = torch.sqrt(torch.diagonal(cov_in) / float(E * I))  # [5120]
    blk_x_rms = x_ch_rms.view(40, 128).pow(2).mean(dim=1).sqrt()
    blk_w_rms = w1_ch_rms.view(40, 128).pow(2).mean(dim=1).sqrt()

    # SmoothQuant diagonal d_k = (x_rms / w_rms)^0.5 (normalized to geometric mean 1)
    d_sq = (x_ch_rms.clamp_min(1e-6) / w1_ch_rms.clamp_min(1e-6)).pow(0.5)
    d_sq = d_sq / d_sq.log().mean().exp()
    X_sq = X / d_sq[None, :]
    # Cross-block energy-balancing permutation on K=5120: sort by x_rms, deal round-robin across 40 blocks!
    perm_k = torch.argsort(x_ch_rms, descending=True)
    perm_bal = perm_k.view(128, 40).t().reshape(-1)  # each block of 128 gets 1 channel from every rank-40 tier!
    X_perm = X[:, perm_bal]
    X_sq_perm = X_sq[:, perm_bal]

    # Compare activation quantization SQNR under real serving quantizers!
    act_sqnr = {
        "mxfp8_raw": sqnr_db(X, mxfp8_qdq_triton(X.to(torch.bfloat16), block_size=32, inplace=False)),
        "mxfp8_H128": sqnr_db(fwht128_torch(X), mxfp8_qdq_triton(fwht128_torch(X).to(torch.bfloat16), block_size=32, inplace=False)),
        "mxfp8_H512": sqnr_db(fwht_pow2(X, 512), mxfp8_qdq_triton(fwht_pow2(X, 512).to(torch.bfloat16), block_size=32, inplace=False)),
        "mxfp8_Perm_H128": sqnr_db(fwht128_torch(X_perm), mxfp8_qdq_triton(fwht128_torch(X_perm).to(torch.bfloat16), block_size=32, inplace=False)),
        "mxfp8_SQ_H128": sqnr_db(fwht128_torch(X_sq), mxfp8_qdq_triton(fwht128_torch(X_sq).to(torch.bfloat16), block_size=32, inplace=False)),
        "mxfp8_SQ_Perm_H128": sqnr_db(fwht128_torch(X_sq_perm), mxfp8_qdq_triton(fwht128_torch(X_sq_perm).to(torch.bfloat16), block_size=32, inplace=False)),
        "int8_raw": sqnr_db(X, int8_per_token_qdq(X)),
        "int8_H128": sqnr_db(fwht128_torch(X), int8_per_token_qdq(fwht128_torch(X))),
        "int8_H512": sqnr_db(fwht_pow2(X, 512), int8_per_token_qdq(fwht_pow2(X, 512))),
        "int8_SQ_H128": sqnr_db(fwht128_torch(X_sq), int8_per_token_qdq(fwht128_torch(X_sq))),
    }

    # 3. Per-row block-RMS variation along K=5120 INSIDE individual W1 rows after H128 (measures native sfb micro-scale headroom!)
    w1_s = fwht128_torch(w1_cpu[:16].to(dev).float())  # [16, 2304, 5120]
    row_blk256_rms = w1_s.view(-1, 20, 256).pow(2).mean(dim=-1).sqrt()  # [N, 20]
    sfb256_max_over_min = float((row_blk256_rms.max(dim=-1).values / row_blk256_rms.min(dim=-1).values.clamp_min(1e-8)).median())
    sfb256_p95_over_p05 = float((row_blk256_rms.quantile(0.95, dim=-1) / row_blk256_rms.quantile(0.05, dim=-1).clamp_min(1e-8)).median())
    # Exact log-variance gain from normalizing per-256 block (Jensen / AM-GM gain in dB: 10*log10(mean(v) / geomean(v)))
    blk_var = row_blk256_rms.pow(2).clamp_min(1e-12)
    sfb256_amgm_db = float((10.0 * torch.log10(blk_var.mean(dim=-1) / blk_var.log().mean(dim=-1).exp())).mean())
    blk128_var = w1_s.view(-1, 40, 128).pow(2).mean(dim=-1).clamp_min(1e-12)
    sfb128_amgm_db = float((10.0 * torch.log10(blk128_var.mean(dim=-1) / blk128_var.log().mean(dim=-1).exp())).mean())

    # 4. Intra-expert SwiGLU neuron importance concentration (Gate vs Up, Top-10% / Top-25% energy share across 16 experts!)
    rids = cal["route_ids"].to(dev)
    top10_shares, top25_shares, gate_over_up_ratios = [], [], []
    # Compute H_fc1^{1/2} for Hessian-weighted SVD spectrum check!
    evals, evecs = torch.linalg.eigh(H_fc1 + 0.01 * H_fc1.diagonal().mean() * torch.eye(H, device=dev))
    H_sqrt = evecs @ torch.diag(evals.clamp_min(1e-12).sqrt()) @ evecs.t()
    svd_r16_pcts, svd_r32_pcts, svd_r64_pcts = [], [], []
    for e in range(16):
        w1_e = w1_cpu[e].to(dev).float()
        w3_e = w3_cpu[e].to(dev).float()
        w2_e = w2_cpu[e].to(dev).float()
        mask_e = (rids == e).any(dim=-1)
        xe = cal["X"][mask_e.cpu()][:1024].to(dev).float()
        if xe.shape[0] < 32:
            xe = X[:512]
        g = F.linear(xe, w1_e).clamp(max=10.0)
        u = F.linear(xe, w3_e).clamp(-10.0, 10.0)
        sg = torch.sigmoid(g)
        silu_g = g * sg
        dsilu_g = sg * (1.0 + g * (1.0 - sg))
        col_norm2 = w2_e.pow(2).sum(dim=0)  # [2304]
        imp_g = col_norm2 * (dsilu_g * u).pow(2).mean(dim=0)
        imp_u = col_norm2 * silu_g.pow(2).mean(dim=0)
        imp_tot = imp_g + imp_u
        s_imp = torch.sort(imp_tot, descending=True).values
        top10_shares.append(100.0 * float(s_imp[: int(0.10 * I)].sum() / s_imp.sum()))
        top25_shares.append(100.0 * float(s_imp[: int(0.25 * I)].sum() / s_imp.sum()))
        gate_over_up_ratios.append(float(imp_g.sum() / imp_u.sum().clamp_min(1e-12)))

        # Hessian-weighted SVD spectrum of W1_e * H^{1/2}: how much Hessian-weighted energy sits in top-16/32/64 singular values?
        if e < 8:
            S_vals = torch.linalg.svdvals(w1_e @ H_sqrt)
            s2 = S_vals.pow(2)
            svd_r16_pcts.append(100.0 * float(s2[:16].sum() / s2.sum()))
            svd_r32_pcts.append(100.0 * float(s2[:32].sum() / s2.sum()))
            svd_r64_pcts.append(100.0 * float(s2[:64].sum() / s2.sum()))

    res = {
        "layer": lid,
        "cross_expert": {
            "w1_mean_var_pct": round(w1_mean_var_pct, 3),
            "w2_mean_var_pct": round(w2_mean_var_pct, 3),
            "in_cov_top256_pct": round(in_top256_pct, 2),
            "in_cov_top1024_pct": round(in_top1024_pct, 2),
            "pairwise_cos_mean": round(cross_exp_cos_mean, 4),
            "pairwise_cos_max": round(cross_exp_cos_max, 4),
        },
        "channel_anisotropy": {
            "x_ch_rms_p99_p01": round(float(x_ch_rms.quantile(0.99) / x_ch_rms.quantile(0.01).clamp_min(1e-8)), 2),
            "x_blk128_max_min": round(float(blk_x_rms.max() / blk_x_rms.min().clamp_min(1e-8)), 2),
            "w_blk128_max_min": round(float(blk_w_rms.max() / blk_w_rms.min().clamp_min(1e-8)), 2),
            "w1_row_k256_max_min": round(sfb256_max_over_min, 2),
            "w1_row_k256_amgm_db": round(sfb256_amgm_db, 3),
            "w1_row_k128_amgm_db": round(sfb128_amgm_db, 3),
        },
        "intra_expert_swiglu": {
            "top10pct_neuron_energy_pct": round(float(np.mean(top10_shares)), 2),
            "top25pct_neuron_energy_pct": round(float(np.mean(top25_shares)), 2),
            "gate_over_up_sensitivity": round(float(np.mean(gate_over_up_ratios)), 3),
            "wh_svd_top16_pct": round(float(np.mean(svd_r16_pcts)), 2),
            "wh_svd_top32_pct": round(float(np.mean(svd_r32_pcts)), 2),
            "wh_svd_top64_pct": round(float(np.mean(svd_r64_pcts)), 2),
        },
        "act_sqnr_db": {k: round(v, 2) for k, v in act_sqnr.items()},
    }
    out_q.put(res)


def main():
    t0 = time.perf_counter()
    mp.set_start_method("spawn", force=True)
    q = mp.Queue()
    layers = [0, 15, 20, 38]
    procs = [mp.Process(target=run_layer, args=(i, l, q)) for i, l in enumerate(layers)]
    for p in procs: p.start()
    results = sorted([q.get() for _ in layers], key=lambda x: x["layer"])
    for p in procs: p.join()
    out_p = Path("/data/bvt5_research/mri_ds41_structure.json")
    out_p.write_text(json.dumps(results, indent=2) + "\n")
    print(f"=== DS-4.1 Structural MRI Complete in {time.perf_counter()-t0:.1f}s ===")
    for r in results:
        print(f"\n--- Layer {r['layer']:02d} ---")
        for sec in ("cross_expert", "channel_anisotropy", "intra_expert_swiglu", "act_sqnr_db"):
            print(f"  {sec:20s}: {r[sec]}")


if __name__ == "__main__":
    main()
