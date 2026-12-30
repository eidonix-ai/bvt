#!/usr/bin/env python3
"""16-GPU Apples-to-Apples BOS=0 vs no-BOS OOD Raw-Text Audit (`ood_val_16_clean`, FP64 full 129,280 vocab).

Proves quantitatively why no-BOS mid-document slices (`id0 != 0`) exhibit a ~49x prefix spike
(`p0..63` vs `p64..2047`) even on the unquantized Native MXFP4 Teacher, and measures every model
(BVT v4 2.45 Run A S1024, BVT v4 2.52 PTQ, BVT v5 PURE 2.52 PTQ, BVT v5 prod600 S450, and
BVT v5 PURE 2.52 QAD v2.1-Hybrid Winner) on:
  1. Original `ood_val_16_clean` (no-BOS) vs B200 BF16 teacher (`all`, `p0..63`, `p64..2047`)
  2. Original `ood_val_16_clean` (no-BOS) vs Native MXFP4 Blackwell Teacher (`all`, `p0..63`, `p64..2047`)
  3. BOS=0 prepended `ood_val_16_bos0` (`[0] + ids[:-1]`) vs Native MXFP4 Blackwell Teacher (`all`, `p0..63`, `p64..2047`)
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

for _p in ("/data/bvt5_research", "/data/bvt4_ds41_245bpw/scripts"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bvt4_hyb_autograd_rooftop as _bvt4_moe
import bvt5_hyb_autograd_rooftop as _bvt5_moe
from diag_kld_breakdown_bvt5_16gpu import (
    load_qad_checkpoint_into_model,
    tokenwise_kld_entropy_fp64,
)
from exp_e_exposure_bias_and_f_dspark_16gpu import (
    MXFP4_LUT_16,
    NativeMXFP4LayerStore,
    forward_with_dspark_taps,
)
from train_bvt4_dp2_ep16_rooftop_v2 import DS41RooftopFullModel as DS41BVT4Model
from train_bvt5_dp2_ep16_rooftop_v2 import DS41RooftopFullModel as DS41BVT5Model

SNAP = Path(
    "/root/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/"
    "snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522"
)
OOD_DIR = Path("/data/trellismx-1214-250bpw-v8-onpolicy/eval/ood_val_16_clean")


def _summarize_arrays(arrays_per_seq: list[tuple[np.ndarray, ...]]) -> dict[str, Any]:
    def _agg(slicer) -> dict[str, Any]:
        kl = np.concatenate([a[0][slicer] for a in arrays_per_seq])
        klr = np.concatenate([a[1][slicer] for a in arrays_per_seq])
        tv = np.concatenate([a[2][slicer] for a in arrays_per_seq])
        t1 = np.concatenate([a[3][slicer] for a in arrays_per_seq])
        pm = np.concatenate([a[5][slicer] for a in arrays_per_seq])
        qat = np.concatenate([a[6][slicer] for a in arrays_per_seq])
        fr = np.concatenate([a[7][slicer] for a in arrays_per_seq])
        m95 = (pm >= 0.95) & (t1 > 0.5)
        n95 = int(m95.sum())
        lk80 = int((m95 & (qat < 0.80)).sum())
        return {
            "n": int(kl.size),
            "mean_kl": float(kl.mean()),
            "kl_rev": float(klr.mean()),
            "flip_regret": float(fr.mean()),
            "dag_kl": float(kl.mean() + fr.mean()),
            "mean_tv": float(tv.mean()),
            "top1_pct": float(100.0 * t1.mean()),
            "p99_kl": float(np.percentile(kl, 99.0)),
            "max_kl": float(kl.max()),
            "reqat_leak80_n": lk80,
            "reqat_leak80_pct": float(100.0 * lk80 / max(n95, 1)),
            "reqat_p95_agree_n": n95,
        }

    return {
        "all": _agg(slice(None)),
        "p0_15": _agg(slice(0, 16)),
        "p0_63": _agg(slice(0, 64)),
        "p64_2047": _agg(slice(64, None)),
    }


def _gather_all(arrs: tuple[np.ndarray, ...], rank: int) -> list[tuple[np.ndarray, ...]] | None:
    gathered: list[Any] | None = [None] * 16 if rank == 0 else None
    dist.gather_object(arrs, gathered, dst=0)
    return gathered


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v21-ckpt-stage0", type=str, required=True)
    ap.add_argument("--v21-ckpt-stage1", type=str, required=True)
    ap.add_argument("--v21-label", type=str, default="BVT5_PURE_252_QADv21_Hybrid")
    ap.add_argument("--out-json", type=str, required=True)
    args = ap.parse_args()

    _bvt4_moe.PACKED_CODES_MODE = True
    _bvt4_moe.FP8_FWD_Y_A2A = False
    _bvt5_moe.PACKED_CODES_MODE = True
    _bvt5_moe.FP8_FWD_Y_A2A = False

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    assert dist.get_world_size() == 16
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.new_group(list(range(16)))

    t0 = time.perf_counter()
    ref_o = load_file(str(OOD_DIR / "cuts-2048" / f"ood2k-{rank:03d}.safetensors"))
    ids_nobos = ref_o["input_ids"].long()  # [2048], id0 != 0
    ids_bos0 = torch.cat([torch.zeros(1, dtype=torch.long), ids_nobos[:-1]], dim=0)  # [2048], id0 == 0
    lg_b200_nobos = ref_o["logits"][:-1].to(dev)  # [2047, V]

    cfg_json = json.loads((SNAP / "config.json").read_text())
    true_vocab = int(cfg_json.get("vocab_size", 129280))
    wmap = json.loads((SNAP / "model.safetensors.index.json").read_text())["weight_map"]

    results: dict[str, Any] = {
        "meta": {
            "ood_dir": str(OOD_DIR),
            "true_vocab_size": true_vocab,
            "n_seqs": 16,
            "seq_len": int(ids_nobos.numel()),
            "nobos_id0_is_zero_count": int(0),
            "bos0_prepended": True,
        },
        "models": {},
    }

    # 1. Native MXFP4 Teacher (Blackwell serving precision: 0% MoE quant) on BOTH no-BOS and BOS=0!
    model_bvt4 = DS41BVT4Model(
        SNAP, Path("/data/bvt4_ds41_245bpw/runB_252_e2e/sidecars_tp2"),
        dev, rank, 16, 0, 1, ep_group, None, alloc_act_cache=False,
    )
    head_w_f32 = model_bvt4.head_w.float()
    lut = torch.from_numpy(MXFP4_LUT_16).to(dev)
    native_stores = [NativeMXFP4LayerStore(lid, 24, rank * 24, SNAP, wmap, dev) for lid in range(40)]

    h_nat_nobos, _ = forward_with_dspark_taps(model_bvt4, ids_nobos.unsqueeze(0), native_stores=native_stores, lut=lut)
    lg_nat_nobos = F.linear(h_nat_nobos[0, :-1].float(), head_w_f32)
    h_nat_bos0, _ = forward_with_dspark_taps(model_bvt4, ids_bos0.unsqueeze(0), native_stores=native_stores, lut=lut)
    lg_nat_bos0 = F.linear(h_nat_bos0[0, :-1].float(), head_w_f32)
    del h_nat_nobos, h_nat_bos0, native_stores
    gc.collect()
    torch.cuda.empty_cache()

    # Teacher vs B200 BF16 on no-BOS
    arr_t_b200 = tokenwise_kld_entropy_fp64(lg_b200_nobos, lg_nat_nobos, true_vocab_size=true_vocab)
    g_t_b200 = _gather_all(arr_t_b200, rank)
    if rank == 0:
        results["models"]["Native_MXFP4_Teacher_vs_B200"] = {
            "nobos_vs_b200": _summarize_arrays(g_t_b200),
        }
        s = results["models"]["Native_MXFP4_Teacher_vs_B200"]["nobos_vs_b200"]
        print(f"[Native MXFP4 vs B200 no-BOS] all={s['all']['mean_kl']:.5f} | p0..15={s['p0_15']['mean_kl']:.5f} | p0..63={s['p0_63']['mean_kl']:.5f} | p64+={s['p64_2047']['mean_kl']:.5f}", flush=True)

    def _eval_model(name: str, m) -> None:
        hw = m.head_w.float()
        h_nb = m._forward_full_inference(ids_nobos.unsqueeze(0))
        lg_nb = F.linear(h_nb[0, :-1].float(), hw)
        h_b0 = m._forward_full_inference(ids_bos0.unsqueeze(0))
        lg_b0 = F.linear(h_b0[0, :-1].float(), hw)
        del h_nb, h_b0

        g_nb_b200 = _gather_all(tokenwise_kld_entropy_fp64(lg_b200_nobos, lg_nb, true_vocab_size=true_vocab), rank)
        g_nb_nat = _gather_all(tokenwise_kld_entropy_fp64(lg_nat_nobos, lg_nb, true_vocab_size=true_vocab), rank)
        g_b0_nat = _gather_all(tokenwise_kld_entropy_fp64(lg_nat_bos0, lg_b0, true_vocab_size=true_vocab), rank)
        del lg_nb, lg_b0
        if rank == 0:
            rec = {
                "nobos_vs_b200": _summarize_arrays(g_nb_b200),
                "nobos_vs_native_mxfp4": _summarize_arrays(g_nb_nat),
                "bos0_vs_native_mxfp4": _summarize_arrays(g_b0_nat),
            }
            results["models"][name] = rec
            print(
                f"[{name:30s}] "
                f"noBOS(B200) all={rec['nobos_vs_b200']['all']['mean_kl']:.5f} p0..63={rec['nobos_vs_b200']['p0_63']['mean_kl']:.5f} p64+={rec['nobos_vs_b200']['p64_2047']['mean_kl']:.5f} | "
                f"noBOS(Nat) all={rec['nobos_vs_native_mxfp4']['all']['mean_kl']:.5f} p0..63={rec['nobos_vs_native_mxfp4']['p0_63']['mean_kl']:.5f} p64+={rec['nobos_vs_native_mxfp4']['p64_2047']['mean_kl']:.5f} | "
                f"BOS=0(Nat) all={rec['bos0_vs_native_mxfp4']['all']['mean_kl']:.5f} p0..63={rec['bos0_vs_native_mxfp4']['p0_63']['mean_kl']:.5f} p64+={rec['bos0_vs_native_mxfp4']['p64_2047']['mean_kl']:.5f} (T1={rec['bos0_vs_native_mxfp4']['all']['top1_pct']:.2f}%, lk={rec['bos0_vs_native_mxfp4']['all']['reqat_leak80_n']})",
                flush=True,
            )

    # 2. BVT v4 2.52 PTQ (already loaded in model_bvt4!)
    _eval_model("BVT4_252_Step0_PTQ", model_bvt4)
    del model_bvt4
    gc.collect()
    torch.cuda.empty_cache()

    # 3. BVT v4 2.45 Run A (No-R150) QAD Final (S1024)
    model_runa = DS41BVT4Model(
        SNAP, Path("/data/bvt4_ds41_245bpw/runA_245_noR150/sidecars_tp2"),
        dev, rank, 16, 0, 1, ep_group, None, alloc_act_cache=False,
    )
    load_qad_checkpoint_into_model(
        model_runa,
        Path("/data/bvt4_ds41_245bpw/runA_245_noR150/qad_run/stage0/ckpt_final_fp16"),
        Path("/data/bvt4_ds41_245bpw/runA_245_noR150/qad_run/stage1/ckpt_final_fp16"),
        rank,
    )
    _eval_model("BVT4_245_RunA_NoR150_S1024", model_runa)
    del model_runa
    gc.collect()
    torch.cuda.empty_cache()

    # 4. BVT v5 PURE 2.52: Step-0 PTQ -> prod600 S450 -> QAD v2.1-Hybrid Winner
    model_v5 = DS41BVT5Model(
        SNAP, Path("/data/bvt5_ds41_252bpw/sidecars_tp2"),
        dev, rank, 16, 0, 1, ep_group, None, alloc_act_cache=False,
    )
    _eval_model("BVT5_PURE_252_Step0_PTQ", model_v5)

    load_qad_checkpoint_into_model(
        model_v5,
        Path("/data/bvt5_ds41_252bpw/qad_v2_prod600/stage0/ckpt_best"),
        Path("/data/bvt5_ds41_252bpw/qad_v2_prod600/stage1/ckpt_best"),
        rank,
    )
    _eval_model("BVT5_PURE_252_QADv2_S450", model_v5)
    del model_v5
    gc.collect()
    torch.cuda.empty_cache()

    model_v5_win = DS41BVT5Model(
        SNAP, Path("/data/bvt5_ds41_252bpw/sidecars_tp2"),
        dev, rank, 16, 0, 1, ep_group, None, alloc_act_cache=False,
    )
    load_qad_checkpoint_into_model(
        model_v5_win,
        Path(args.v21_ckpt_stage0),
        Path(args.v21_ckpt_stage1),
        rank,
    )
    _eval_model(args.v21_label, model_v5_win)

    if rank == 0:
        results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2) + "\n")
        print(f"[BOS-AUDIT] Saved -> {out_p} in {results['elapsed_sec']}s", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
