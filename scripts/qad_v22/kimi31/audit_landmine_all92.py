#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deliverable 1: Full 92-Layer Audit of Kimi-K3.1-Pro routed_expert_norm, H_fc1, W1/W3/W2 row_scales & FP16 E4M3 range."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

for _p in (
    "/data/kimi31_bvt_hyb_int8",
    "/data/bvt4_ds41_245bpw/scripts",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bvt4_codec import P1_8K_D2_INV_RMS, P1_8K_D2_RMS, fwht128_torch
from kimi31_common import (
    DEFAULT_MODEL_DIR,
    H_MOE,
    I_FULL,
    NUM_EXPERTS,
    PREFIX,
    load_experts_dequant_f32,
    load_weight_map,
    situ_f32,
)

TP_SIZE = 8
I_LOC = I_FULL // TP_SIZE  # 384
FP16_MIN_NORMAL = 2.0 ** -14  # 6.103515625e-5
FP16_MIN_SUBNORMAL = 2.0 ** -24  # 5.960464477539063e-8


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    model_dir = DEFAULT_MODEL_DIR
    cal_dir = Path("/data/kimi31_bvt_hyb_int8/phase0_cal")
    val_dir = Path("/data/kimi31_bvt_hyb_int8/phase0_val_acts_all92")
    wmap = load_weight_map(model_dir)

    # Sample 32 evenly spaced experts on every layer, and ALL 896 on critical layers
    sample_eids = [int(round(i * (NUM_EXPERTS - 1) / 31)) for i in range(32)]
    deep_layers = {1, 2, 3, 24, 36, 37, 40, 44, 48, 51, 52, 60, 83, 91, 92}

    rows = []
    for l in range(1, 93):
        mp = f"{PREFIX}.layers.{l}.block_sparse_moe"
        k_norm = f"{mp}.routed_expert_norm.weight"
        k_down = f"{mp}.routed_expert_down_proj.weight"
        k_up = f"{mp}.routed_expert_up_proj.weight"

        with safe_open(str(model_dir / wmap[k_norm]), framework="pt", device="cpu") as fh:
            rn = fh.get_tensor(k_norm).float()
        with safe_open(str(model_dir / wmap[k_down]), framework="pt", device="cpu") as fh:
            r_down = fh.get_tensor(k_down).float()
        with safe_open(str(model_dir / wmap[k_up]), framework="pt", device="cpu") as fh:
            r_up = fh.get_tensor(k_up).float()

        rn_rms = float(rn.pow(2).mean().sqrt().item())
        rn_abs_min = float(rn.abs().min().item())
        rn_abs_max = float(rn.abs().max().item())
        down_rms = float(r_down.pow(2).mean().sqrt().item())
        up_rms = float(r_up.pow(2).mean().sqrt().item())

        # H_fc1 (Hessian of x_lat input to expert gate_proj/up_proj = w1/w3)
        hd = torch.load(cal_dir / f"H_fc1_L{l:02d}.pt", map_location="cpu", weights_only=False)
        H_fc1 = (hd["H_fc1"] if isinstance(hd, dict) else hd).to(torch.float64)
        h_diag = torch.diagonal(H_fc1)
        h_mean = float(h_diag.mean().item())
        h_min = float(h_diag.min().item())
        h_max = float(h_diag.max().item())
        h_p05 = float(torch.quantile(h_diag, 0.05).item())

        # Also check x_lat RMS from val_acts
        va = torch.load(val_dir / f"val_acts_L{l:02d}.pt", map_location="cpu", weights_only=False)
        X_val = va["X"].to(device=device, dtype=torch.float32)
        x_rms = float(X_val.pow(2).mean().sqrt().item())

        # Load sample experts on GPU 0 and measure FWHT128 row scales (unit-RMS and FLARE raw-E4M3)
        w1, w3, w2 = load_experts_dequant_f32(model_dir, wmap, l, sample_eids, device)
        # Note: FWHT128 is orthogonal -> row RMS of FWHT128(W) == row RMS of W!
        # Verify on W2 per TP8 rank [n, 3584, 384] as well!
        rs_w1 = w1.pow(2).mean(dim=-1).sqrt()  # [32, 3072]
        rs_w3 = w3.pow(2).mean(dim=-1).sqrt()  # [32, 3072]
        rs_w2_tp8 = w2.view(len(sample_eids), H_MOE, TP_SIZE, I_LOC).pow(2).mean(dim=-1).sqrt()  # [32, 3584, 8]

        # Also compute latent_sum RMS on 256 tokens using the 32 sampled experts (and routing weights)
        # Wait: exact single-expert output y_e = W2_e @ situ(W1_e x, W3_e x)
        x_sub = X_val[:256]
        # Compute per-expert post-SiTU H_mid diag mean & output RMS for first 8 sampled experts
        h_mid_means = []
        y_e_rmss = []
        for ci in range(8):
            zg = F.linear(x_sub, w1[ci])
            zu = F.linear(x_sub, w3[ci])
            mid = situ_f32(zg, zu)
            h_mid_means.append(float(mid.pow(2).mean().item()))
            ye = F.linear(mid, w2[ci])
            y_e_rmss.append(float(ye.pow(2).mean().sqrt().item()))

        def _rs_stats(rs: torch.Tensor) -> dict:
            rs_f = rs.reshape(-1)
            rs_flare = rs_f * float(P1_8K_D2_INV_RMS)
            rs_flare_fp16 = rs_flare.to(torch.float16).float()
            rel_err = ((rs_flare_fp16 - rs_flare).abs() / rs_flare.clamp(min=1e-30))
            return {
                "unit_min": float(rs_f.min().item()),
                "unit_p01": float(torch.quantile(rs_f, 0.01).item()),
                "unit_med": float(rs_f.median().item()),
                "unit_max": float(rs_f.max().item()),
                "flare_min": float(rs_flare.min().item()),
                "flare_p01": float(torch.quantile(rs_flare, 0.01).item()),
                "flare_med": float(rs_flare.median().item()),
                "frac_unit_subnorm": float((rs_f < FP16_MIN_NORMAL).float().mean().item()),
                "frac_flare_lt_1e4": float((rs_flare < 1e-4).float().mean().item()),
                "frac_flare_subnorm": float((rs_flare < FP16_MIN_NORMAL).float().mean().item()),
                "frac_flare_lt_1e5": float((rs_flare < 1e-5).float().mean().item()),
                "frac_flare_zero_fp16": float((rs_flare_fp16 == 0.0).float().mean().item()),
                "fp16_rel_err_max": float(rel_err.max().item()),
                "fp16_rel_err_p99": float(torch.quantile(rel_err, 0.99).item()),
            }

        rec = {
            "layer": l,
            "routed_expert_norm_rms": rn_rms,
            "routed_expert_norm_abs_min": rn_abs_min,
            "routed_expert_norm_abs_max": rn_abs_max,
            "routed_down_proj_rms": down_rms,
            "routed_up_proj_rms": up_rms,
            "x_lat_rms": x_rms,
            "H_fc1_diag_mean": h_mean,
            "H_fc1_diag_min": h_min,
            "H_fc1_diag_p05": h_p05,
            "H_fc1_diag_max": h_max,
            "ratio_1e5_to_H_mean": 1e-5 / max(h_mean, 1e-30),
            "ratio_1e6_to_H_mean": 1e-6 / max(h_mean, 1e-30),
            "H_mid_diag_mean_est": float(np.mean(h_mid_means)),
            "y_expert_rms_est": float(np.mean(y_e_rmss)),
            "w1": _rs_stats(rs_w1),
            "w3": _rs_stats(rs_w3),
            "w2_tp8": _rs_stats(rs_w2_tp8),
        }
        rows.append(rec)
        del w1, w3, w2, X_val, H_fc1

    # Deep audit on ALL 896 experts for key layers (L01, L02, L36, L40, L44, L51, L83, L92)
    full_audit = {}
    for l in (1, 2, 36, 40, 44, 51, 83, 92):
        min_w1 = min_w3 = min_w2 = 1e9
        max_w1 = max_w3 = max_w2 = 0.0
        n_w1_sub = n_w3_sub = n_w2_sub = 0
        n_w1_lt1e5 = n_w3_lt1e5 = n_w2_lt1e5 = 0
        n_w1_tot = n_w3_tot = n_w2_tot = 0
        max_rel_w1 = max_rel_w3 = max_rel_w2 = 0.0
        # Also compute exact latent_sum RMS over 128 tokens by running ALL 896 experts on real routes!
        va = torch.load(val_dir / f"val_acts_L{l:02d}.pt", map_location="cpu", weights_only=False)
        X_128 = va["X"][:128].to(device=device, dtype=torch.float32)
        rids_128 = va["route_ids"][:128].to(device=device, dtype=torch.int64)
        rw_128 = va["route_weights"][:128].to(device=device, dtype=torch.float32)
        lat_sum = torch.zeros_like(X_128)

        for e0 in range(0, NUM_EXPERTS, 128):
            e1 = min(NUM_EXPERTS, e0 + 128)
            eids = list(range(e0, e1))
            w1, w3, w2 = load_experts_dequant_f32(model_dir, wmap, l, eids, device)
            for name, t in (("w1", w1), ("w3", w3), ("w2", w2.view(len(eids), H_MOE, TP_SIZE, I_LOC))):
                rs_u = t.pow(2).mean(dim=-1).sqrt().reshape(-1)
                rs_f = rs_u * float(P1_8K_D2_INV_RMS)
                rs_fp16 = rs_f.to(torch.float16).float()
                rel = ((rs_fp16 - rs_f).abs() / rs_f.clamp(min=1e-30)).max().item()
                c_sub = int((rs_f < FP16_MIN_NORMAL).sum().item())
                c_1e5 = int((rs_f < 1e-5).sum().item())
                c_tot = int(rs_f.numel())
                mn = float(rs_f.min().item())
                mx = float(rs_f.max().item())
                if name == "w1":
                    min_w1 = min(min_w1, mn); max_w1 = max(max_w1, mx)
                    n_w1_sub += c_sub; n_w1_lt1e5 += c_1e5; n_w1_tot += c_tot; max_rel_w1 = max(max_rel_w1, rel)
                elif name == "w3":
                    min_w3 = min(min_w3, mn); max_w3 = max(max_w3, mx)
                    n_w3_sub += c_sub; n_w3_lt1e5 += c_1e5; n_w3_tot += c_tot; max_rel_w3 = max(max_rel_w3, rel)
                else:
                    min_w2 = min(min_w2, mn); max_w2 = max(max_w2, mx)
                    n_w2_sub += c_sub; n_w2_lt1e5 += c_1e5; n_w2_tot += c_tot; max_rel_w2 = max(max_rel_w2, rel)

            # Accumulate exact latent_sum for routes hitting e0..e1
            for ci, e in enumerate(eids):
                mask = (rids_128 == e)
                if not bool(mask.any()):
                    continue
                t_idx, k_idx = torch.nonzero(mask, as_tuple=True)
                xe = X_128[t_idx]
                we = rw_128[t_idx, k_idx]
                ye = F.linear(situ_f32(F.linear(xe, w1[ci]), F.linear(xe, w3[ci])), w2[ci])
                lat_sum.index_add_(0, t_idx, ye * we[:, None])
            del w1, w3, w2

        lat_ms = lat_sum.pow(2).mean(dim=-1)  # [128]
        # Test exact sensitivity of RMSNorm(lat_sum, eps=1e-5) to scaling lat_sum by alpha in {2, 4, 8, 16, 32}
        mp = f"{PREFIX}.layers.{l}.block_sparse_moe"
        with safe_open(str(model_dir / wmap[f"{mp}.routed_expert_norm.weight"]), framework="pt", device="cpu") as fh:
            rn_w = fh.get_tensor(f"{mp}.routed_expert_norm.weight").to(device=device, dtype=torch.float32)
        def _rn(v):
            return (v * torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True) + 1e-5)) * rn_w
        ref_out = _rn(lat_sum)
        ref_energy = float(ref_out.pow(2).sum().item())
        scale_sqnr = {}
        for alpha in (2.0, 4.0, 8.0, 16.0, 32.0):
            test_out = _rn(lat_sum * alpha)
            err_e = float((test_out - ref_out).pow(2).sum().item())
            sqnr = 10.0 * math.log10(ref_energy / max(err_e, 1e-30))
            scale_sqnr[f"alpha_{int(alpha)}"] = round(sqnr, 2)

        full_audit[f"L{l:02d}"] = {
            "w1_flare_min": min_w1, "w1_unit_min": min_w1 * float(P1_8K_D2_RMS),
            "w1_flare_max": max_w1, "w1_subnorm_rows": n_w1_sub, "w1_lt1e5_rows": n_w1_lt1e5,
            "w1_tot_rows": n_w1_tot, "w1_fp16_max_rel_err": max_rel_w1,
            "w3_flare_min": min_w3, "w3_unit_min": min_w3 * float(P1_8K_D2_RMS),
            "w3_flare_max": max_w3, "w3_subnorm_rows": n_w3_sub, "w3_lt1e5_rows": n_w3_lt1e5,
            "w3_tot_rows": n_w3_tot, "w3_fp16_max_rel_err": max_rel_w3,
            "w2_flare_min": min_w2, "w2_unit_min": min_w2 * float(P1_8K_D2_RMS),
            "w2_flare_max": max_w2, "w2_subnorm_rows": n_w2_sub, "w2_lt1e5_rows": n_w2_lt1e5,
            "w2_tot_rows": n_w2_tot, "w2_fp16_max_rel_err": max_rel_w2,
            "latent_sum_mean_sq_min": float(lat_ms.min().item()),
            "latent_sum_mean_sq_med": float(lat_ms.median().item()),
            "latent_sum_mean_sq_mean": float(lat_ms.mean().item()),
            "latent_sum_rms": float(lat_ms.mean().sqrt().item()),
            "eps_to_lat_ms_ratio": 1e-5 / max(float(lat_ms.mean().item()), 1e-30),
            "rmsnorm_scale_sqnr_db": scale_sqnr,
        }

    out = {
        "fp16_min_normal": FP16_MIN_NORMAL,
        "fp16_min_subnormal": FP16_MIN_SUBNORMAL,
        "p1_8k_d2_rms": float(P1_8K_D2_RMS),
        "p1_8k_d2_inv_rms": float(P1_8K_D2_INV_RMS),
        "layers_all92": rows,
        "full_896_audit": full_audit,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_path = Path("/data/kimi31_bvt41_hyb_e4m3/audit_landmine_all92.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n")

    # Print crisp summary table
    print(f"=== Kimi-K3.1-Pro 92-Layer Landmine Audit ({out['elapsed_s']}s) ===")
    print(f"{'L':>3} | {'rn_rms':>8} | {'x_rms':>8} | {'H_fc1_mn':>9} | {'1e-5/H':>7} | {'w1_fl_mn':>9} | {'w3_fl_mn':>9} | {'w2_fl_mn':>9} | {'w1_sub%':>7} | {'w2_sub%':>7}")
    for r in rows:
        l = r["layer"]
        if l in (1, 2, 3, 4, 10, 24, 34, 35, 36, 37, 38, 40, 44, 48, 50, 51, 52, 60, 72, 83, 88, 91, 92):
            print(
                f"{l:3d} | {r['routed_expert_norm_rms']:8.4f} | {r['x_lat_rms']:8.4f} | "
                f"{r['H_fc1_diag_mean']:9.2e} | {r['ratio_1e5_to_H_mean']:7.2f} | "
                f"{r['w1']['flare_min']:9.2e} | {r['w3']['flare_min']:9.2e} | {r['w2_tp8']['flare_min']:9.2e} | "
                f"{100*r['w1']['frac_flare_subnorm']:6.2f}% | {100*r['w2_tp8']['frac_flare_subnorm']:6.2f}%"
            )

    print("\n=== ALL-896 EXPERT EXACT AUDIT ===")
    for k, v in full_audit.items():
        print(
            f"{k}: w1_fl_min={v['w1_flare_min']:.2e} (sub={v['w1_subnorm_rows']}/{v['w1_tot_rows']}={100*v['w1_subnorm_rows']/v['w1_tot_rows']:.2f}%, <1e-5={v['w1_lt1e5_rows']}, maxRel={v['w1_fp16_max_rel_err']:.3f}) | "
            f"w3_fl_min={v['w3_flare_min']:.2e} (sub={100*v['w3_subnorm_rows']/v['w3_tot_rows']:.2f}%, maxRel={v['w3_fp16_max_rel_err']:.3f}) | "
            f"w2_fl_min={v['w2_flare_min']:.2e} (sub={100*v['w2_subnorm_rows']/v['w2_tot_rows']:.2f}%, <1e-5={v['w2_lt1e5_rows']}, maxRel={v['w2_fp16_max_rel_err']:.3f}) | "
            f"lat_rms={v['latent_sum_rms']:.3e} (eps/ms={v['eps_to_lat_ms_ratio']:.2e}) | rmsnorm_sqnr={v['rmsnorm_scale_sqnr_db']}"
        )


if __name__ == "__main__":
    main()
