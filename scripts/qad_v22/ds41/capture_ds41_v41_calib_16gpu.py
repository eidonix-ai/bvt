#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""16-GPU Native-Teacher BVT v4.1 Calibration + Output-Fisher Capture on EidoCal-PTQ v1.2.0.

Runs cleanly on a 16-GPU Blackwell node (16x RTX PRO 6000 Blackwell, EP=16, 100% native MXFP4 teacher — ZERO quantization bias!):
  - Pass A (~90-150s): Forward ALL packed BOS-clean `EidoCal-PTQ v1.2.0` sequences through exact native
    DS-4.1 teacher (`NativeTeacherMxfp4ExpertStore`) -> saves:
      * `H_fc1_kl.pt` (`H_fc1 [40, 5120, 5120]` FP64->FP32, `w_sum`, `route_counts [40, 384]`,
                       `route_counts_by_domain`, `w_sq_sum [40, 384]`, `w_sq_by_domain`)
      * `layer_00..39.pt` (`X`, `route_ids`, `route_weights`, `g_tok`, strided to `--target-kept-tokens`,
                           default ~200K tokens/layer -> rich per-expert W1/W2 coverage!)
      * `usage_v12.json` & `calib_v12_qc.json` (zero-hit / <100-hit expert audit!)
  - Pass B (~35s): Backward 64 BOS-clean 4K on-policy sequences (262K tokens) through the exact native
    DS-4.1 teacher under QAD v2.2 composite logit loss -> saves true end-to-end per-channel Output Fisher
    diagonal `output_fisher_y.pt` (`[40, 5120]`) for `h_per_row=1` on BOTH `W13` and `W2` right at Step-0 PTQ!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

for extra_p in (
    str(Path(__file__).resolve().parent),
    os.environ.get("DS41_TRELLIS_DIR", ""),
    "/data/bvt41_ds41_252bpw/scripts",
    "/data/bvt4_ds41_245bpw/scripts",
    "/data/trellismx-1214-250bpw-v8-onpolicy/src",
    "/data/prq3-moe-qad/src",
    "/data/ssd2/prq3-moe-qad/src",
):
    if extra_p and Path(extra_p).is_dir() and extra_p not in sys.path:
        sys.path.insert(0, extra_p)

import bvt41_hyb_autograd_rooftop as _rooftop_moe
from bvt4_codec import K32_PERM_LIST, fwht128_torch
from bvt4_dense_rooftop_ops import ste_rmsnorm_rooftop as _ste_rmsnorm
from bvt41_hyb_autograd_rooftop import (
    TrellisMoEStepState,
    _stage_bvt4_moe_backward_and_step,
    _stage_bvt4_moe_forward_only,
)
from ds41_trellis.ds41_model import DEFAULT_SNAPSHOT, _ShardLoader
from train_bvt41_dp2_ep16_qadv22 import (
    DS41RooftopFullModel,
    TOK_BOS,
    classify_target_roles_fast,
    compute_composite_logit_loss_and_grad,
)

MXFP4_LUT_16 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


class NativeTeacherMxfp4ExpertStore(torch.nn.Module):
    """Exact native DS-4.1 MXFP4 teacher store supporting BOTH forward & backward (for Output-Fisher capture!)."""

    def __init__(
        self,
        layer_id: int,
        e0: int,
        n_local: int,
        loader: _ShardLoader,
        device: torch.device,
        k32_perm_t: torch.Tensor,
        mxfp4_lut: torch.Tensor,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.n_local = n_local
        self.device = device
        self.k32_perm_t = k32_perm_t
        self.mxfp4_lut = mxfp4_lut

        w13_q_list, w13_s_list = [], []
        w2_q_list, w2_s_list = [], []
        for le in range(n_local):
            ge = e0 + le
            pfx = f"layers.{layer_id}.ffn.experts.{ge}"
            w1_q = loader.get(f"{pfx}.w1.weight").view(torch.uint8)
            w1_s = loader.get(f"{pfx}.w1.scale").view(torch.uint8)
            w3_q = loader.get(f"{pfx}.w3.weight").view(torch.uint8)
            w3_s = loader.get(f"{pfx}.w3.scale").view(torch.uint8)
            w2_q = loader.get(f"{pfx}.w2.weight").view(torch.uint8)
            w2_s = loader.get(f"{pfx}.w2.scale").view(torch.uint8)
            w13_q_list.append(torch.cat([w1_q, w3_q], dim=0))
            w13_s_list.append(torch.cat([w1_s, w3_s], dim=0))
            w2_q_list.append(w2_q)
            w2_s_list.append(w2_s)
        self.w13_q = torch.stack(w13_q_list, dim=0).to(device, non_blocking=True)
        self.w13_s = torch.stack(w13_s_list, dim=0).to(device, non_blocking=True)
        self.w2_q = torch.stack(w2_q_list, dim=0).to(device, non_blocking=True)
        self.w2_s = torch.stack(w2_s_list, dim=0).to(device, non_blocking=True)

    @torch.no_grad()
    def _deq_and_rotate(self, wu8: torch.Tensor, su8: torch.Tensor) -> torch.Tensor:
        E, N, Khalf = wu8.shape
        K = Khalf * 2
        codes = torch.stack((wu8 & 15, wu8 >> 4), dim=-1).reshape(E, N, K).long()
        vals = self.mxfp4_lut[codes].reshape(E, N, K // 32, 32)
        sc = torch.ldexp(torch.ones_like(su8, dtype=torch.float32), su8.int() - 127)
        wf = (vals * sc.unsqueeze(-1)).reshape(E, N, K)
        wr = fwht128_torch(wf).view(E, N, K // 32, 32)
        wr = wr.index_select(-1, self.k32_perm_t).reshape(E, N, K)
        return wr.to(torch.bfloat16)

    @torch.no_grad()
    def dequant_w13_bf16(self) -> torch.Tensor:
        return self._deq_and_rotate(self.w13_q, self.w13_s)

    @torch.no_grad()
    def dequant_w2_bf16(self) -> torch.Tensor:
        return self._deq_and_rotate(self.w2_q, self.w2_s)

    @torch.no_grad()
    def accum_scale_grads_from_dots_(self, dot_g, dot_u, dot_d0, dot_d1) -> None:
        del dot_g, dot_u, dot_d0, dot_d1
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-pt", type=Path, required=True, help="Packed EidoCal-PTQ v1.2.0 .pt from pack_eidocal_v12_ds41.py")
    ap.add_argument("--dummy-sidecar-dir", type=Path, default=Path("/data/bvt4_ds41_245bpw/runB_252_e2e/sidecars_tp2"),
                    help="Used only to construct DS41RooftopFullModel before immediately swapping all 40L to NativeTeacherMxfp4ExpertStore")
    ap.add_argument("--teacher-dir", type=Path, default=Path("/data/bvt33_pair8k/teacher_idx_268m_onpolicy"))
    ap.add_argument("--hfinal-dir", type=Path, default=Path(os.environ.get("HFINAL_DIR", "./teacher_hfinal")))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--snapshot-dir", type=Path, default=Path(os.environ.get("DS41_SNAPSHOT_DIR", str(DEFAULT_SNAPSHOT))))
    ap.add_argument("--target-kept-tokens", type=int, default=200000, help="Target subsampled tokens saved per layer in layer_XX.pt")
    ap.add_argument("--fisher-batches", type=int, default=4, help="16-GPU 4K batches for Output-Fisher (4 = 64 seqs = 262K tok)")
    ap.add_argument("--skip-fisher", action="store_true")
    args = ap.parse_args()

    _rooftop_moe.PACKED_CODES_MODE = True
    _rooftop_moe.FP8_FWD_Y_A2A = False
    _rooftop_moe.CACHE_X_RECV_IN_META = True

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == 16, f"Expected 16 GPUs (EP=16), got {world}"
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.new_group(list(range(world)))

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    t_init = time.perf_counter()
    model = DS41RooftopFullModel(
        args.snapshot_dir, args.dummy_sidecar_dir, dev, rank, world, 0, 1, ep_group, None,
        max_seq_len=4096, alloc_act_cache=(not args.skip_fisher), freeze_engram=True,
    )
    # Free dummy BVT4 stores and replace ALL 40 layers with exact NativeTeacherMxfp4ExpertStore!
    k32_perm_t = torch.tensor(K32_PERM_LIST, dtype=torch.long, device=dev)
    mxfp4_lut = MXFP4_LUT_16.to(dev)
    loader = _ShardLoader(args.snapshot_dir)
    n_local = model.cfg.n_routed_experts // world
    e0 = rank * n_local
    for lid in range(40):
        model.layers[lid].expert_store = NativeTeacherMxfp4ExpertStore(lid, e0, n_local, loader, dev, k32_perm_t, mxfp4_lut)
    torch.cuda.empty_cache()
    if rank == 0:
        print(
            f"[V4.1 CALIB] Swapped ALL 40L to exact Native MXFP4 Teacher in {time.perf_counter()-t_init:.1f}s "
            f"(VRAM={torch.cuda.memory_allocated(dev)/(1024**3):.2f} GiB)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Pass A: Forward ALL EidoCal-PTQ v1.2.0 sequences through exact native teacher
    # ------------------------------------------------------------------
    t_a = time.perf_counter()
    pack = torch.load(args.pack_pt, map_location="cpu", weights_only=False)
    all_ids = pack["input_ids"]
    all_amask = pack["assistant_mask"]
    all_lens = pack["real_token_lengths"]
    all_styles = pack["style_ids"]
    all_domains = pack["domain_ids"]
    styles_list = list(pack["styles"])
    domains_list = list(pack["domains"])
    raw_style_id = styles_list.index("raw_text") if "raw_text" in styles_list else -1
    num_seqs = int(all_ids.shape[0])
    total_real_toks = int(all_lens.sum().item())
    stride = max(1, int(round(float(total_real_toks) / float(max(args.target_kept_tokens, 1)))))
    n_batches = (num_seqs + world - 1) // world
    n_doms = len(domains_list)
    E_full = model.cfg.n_routed_experts

    if rank == 0:
        print(
            f"[Pass A] {num_seqs:,} seqs | {total_real_toks:,} non_pad_tokens | "
            f"stride={stride} (~{total_real_toks//stride:,} kept tok/layer) | domains={domains_list}",
            flush=True,
        )

    H_sum = [torch.zeros((model.cfg.dim, model.cfg.dim), dtype=torch.float64, device=dev) for _ in range(40)]
    w_sum = torch.zeros((40,), dtype=torch.float64, device=dev)
    route_counts = torch.zeros((40, E_full), dtype=torch.int64, device=dev)
    route_counts_dom = torch.zeros((n_doms, 40, E_full), dtype=torch.int64, device=dev)
    w_sq_sum = torch.zeros((40, E_full), dtype=torch.float64, device=dev)
    w_sq_dom = torch.zeros((n_doms, 40, E_full), dtype=torch.float64, device=dev)
    dom_tok_counts = torch.zeros((n_doms,), dtype=torch.int64, device=dev)

    kept_X: list[list[torch.Tensor]] = [[] for _ in range(40)]
    kept_rids: list[list[torch.Tensor]] = [[] for _ in range(40)]
    kept_rw: list[list[torch.Tensor]] = [[] for _ in range(40)]
    kept_g: list[list[torch.Tensor]] = [[] for _ in range(40)]

    with torch.inference_mode():
        for b_idx in range(n_batches):
            seq_idx = b_idx * world + rank
            is_real_rank = seq_idx < num_seqs
            use_idx = seq_idx if is_real_rank else 0
            rlen = int(all_lens[use_idx].item())
            dom_id = int(all_domains[use_idx].item())
            ids_1 = all_ids[use_idx : use_idx + 1, :rlen].contiguous()
            amask_1 = all_amask[use_idx, :rlen]
            is_raw_seq = int(all_styles[use_idx].item()) == raw_style_id
            # Uniform token weighting for raw_text (1.0), gentle role tilt (1.4 asst / 0.6 prompt) on chat/multiturn
            if is_raw_seq:
                g_seq = torch.ones((rlen,), dtype=torch.float32, device=dev)
            else:
                g_seq = torch.where(amask_1.to(dev) > 0, torch.full((rlen,), 1.4, device=dev), torch.full((rlen,), 0.6, device=dev))
            if is_real_rank:
                dom_tok_counts[dom_id] += rlen

            B, S = ids_1.shape
            T = B * S
            engram_hashes_cpu = model.hasher.hash_ids(ids_1)
            h = F.embedding(ids_1.long(), model.embed_w_cpu).to(device=dev).unsqueeze(2).repeat(1, 1, model.cfg.hc_mult, 1)
            pre_mix = h.new_zeros(B, S, model.cfg.hc_mult, dtype=torch.float32)
            pre_mix[:, :, 0] = 1.0
            shared_state: dict[str, Any] = {}

            for lid, layer in enumerate(model.layers):
                emb_gpu = layer.engram_table.lookup_to_device(engram_hashes_cpu[:, :, layer.engram_hash_idx, :], dev) if layer.engram_table is not None else None
                h_mid, _, x_moe_in, _ = layer._run_attn_block(
                    h, pre_mix, emb_gpu, model.freqs_swa, model.freqs_comp, shared_state, is_backward_recompute=False,
                )
                x_flat = x_moe_in.reshape(T, model.cfg.dim)
                indices, route_w = layer.route_tokens(x_flat)

                if is_real_rank:
                    xf = x_flat.float()
                    xw = xf * g_seq.sqrt().unsqueeze(1)
                    H_sum[lid].add_((xw.t() @ xw).double())
                    w_sum[lid] += g_seq.double().sum()

                    flat_idx = indices.reshape(-1)
                    bc = torch.bincount(flat_idx, minlength=E_full)
                    route_counts[lid].add_(bc)
                    route_counts_dom[dom_id, lid].add_(bc)
                    w2_flat = route_w.reshape(-1).double().pow(2)
                    w_sq_sum[lid].scatter_add_(0, flat_idx, w2_flat)
                    w_sq_dom[dom_id, lid].scatter_add_(0, flat_idx, w2_flat)

                    sl = slice(0, rlen, stride)
                    kept_X[lid].append(x_flat[sl].to(torch.bfloat16).cpu())
                    kept_rids[lid].append(indices[sl].to(torch.int16).cpu())
                    kept_rw[lid].append(route_w[sl].to(torch.float16).cpu())
                    kept_g[lid].append(g_seq[sl].cpu())

                y_routed, _, _ = _stage_bvt4_moe_forward_only(
                    x_flat, indices, route_w, layer.expert_store, ep_group, world,
                    None, None, return_x_packed=False,
                )
                h, pre_mix, _ = layer._run_shared_and_combine(h_mid, x_moe_in, y_routed.view(B, S, model.cfg.dim))

            if rank == 0 and ((b_idx + 1) % 10 == 0 or b_idx == n_batches - 1):
                print(f"[Pass A] batch {b_idx+1:3d}/{n_batches} done ({time.perf_counter()-t_a:.1f}s)", flush=True)

    dist.all_reduce(w_sum, op=dist.ReduceOp.SUM, group=ep_group)
    dist.all_reduce(route_counts, op=dist.ReduceOp.SUM, group=ep_group)
    dist.all_reduce(route_counts_dom, op=dist.ReduceOp.SUM, group=ep_group)
    dist.all_reduce(w_sq_sum, op=dist.ReduceOp.SUM, group=ep_group)
    dist.all_reduce(w_sq_dom, op=dist.ReduceOp.SUM, group=ep_group)
    dist.all_reduce(dom_tok_counts, op=dist.ReduceOp.SUM, group=ep_group)

    H_fc1_all = torch.empty((40, model.cfg.dim, model.cfg.dim), dtype=torch.float32) if rank == 0 else None
    for lid in range(40):
        dist.all_reduce(H_sum[lid], op=dist.ReduceOp.SUM, group=ep_group)
        if rank == 0:
            H_fc1_all[lid] = (H_sum[lid] / w_sum[lid].clamp_min(1.0)).float().cpu()
        H_sum[lid] = torch.empty(0)

    if rank == 0:
        rc_cpu = route_counts.cpu()
        rc_dom_cpu = route_counts_dom.cpu()
        wsq_cpu = w_sq_sum.cpu()
        wsq_dom_cpu = w_sq_dom.cpu()
        dtok_cpu = dom_tok_counts.cpu()
        torch.save({
            "H_fc1": H_fc1_all,
            "w_sum": w_sum.cpu(),
            "route_counts": rc_cpu,
            "route_counts_by_domain": {domains_list[d]: rc_dom_cpu[d] for d in range(n_doms)},
            "w_sq_sum": wsq_cpu,
            "w_sq_by_domain": {domains_list[d]: wsq_dom_cpu[d] for d in range(n_doms)},
            "n_tokens_by_domain": {domains_list[d]: int(dtok_cpu[d].item()) for d in range(n_doms)},
            "domains": domains_list,
        }, args.out_dir / "H_fc1_kl.pt")
        del H_fc1_all

        (args.out_dir / "usage_v12.json").write_text(json.dumps({
            "domains": domains_list,
            "n_tokens_by_domain": {domains_list[d]: int(dtok_cpu[d].item()) for d in range(n_doms)},
            "route_counts": rc_cpu.tolist(),
            "w_sq_sum": wsq_cpu.tolist(),
        }) + "\n")

        zero_hits = int((rc_cpu == 0).sum().item())
        lt100_hits = int((rc_cpu < 100).sum().item())
        min_hit = int(rc_cpu.min().item())
        med_hit = float(rc_cpu.float().median().item())
        p99_p01 = float((rc_cpu.float().quantile(0.99) / rc_cpu.float().quantile(0.01).clamp_min(1.0)).item())
        qc = {
            "total_real_tokens": int(dtok_cpu.sum().item()),
            "zero_hit_experts": zero_hits,
            "lt100_hit_experts": lt100_hits,
            "min_expert_hits": min_hit,
            "median_expert_hits": round(med_hit, 1),
            "p99_over_p01_skew": round(p99_p01, 2),
            "tokens_by_domain": {domains_list[d]: int(dtok_cpu[d].item()) for d in range(n_doms)},
        }
        (args.out_dir / "calib_v12_qc.json").write_text(json.dumps(qc, indent=2) + "\n")
        print(
            f"[Pass A QC] total_tok={qc['total_real_tokens']:,} | zero_hit={zero_hits} | <100_hit={lt100_hits} | "
            f"min_hit={min_hit} med={med_hit:.0f} p99/p01={p99_p01:.2f}x",
            flush=True,
        )

    for lid in range(40):
        pay = (
            torch.cat(kept_X[lid], dim=0),
            torch.cat(kept_rids[lid], dim=0),
            torch.cat(kept_rw[lid], dim=0),
            torch.cat(kept_g[lid], dim=0),
        )
        kept_X[lid] = kept_rids[lid] = kept_rw[lid] = kept_g[lid] = []
        gathered = [None] * world if rank == 0 else None
        dist.gather_object(pay, gathered, dst=0, group=ep_group)
        if rank == 0:
            X_l = torch.cat([g[0] for g in gathered], dim=0).contiguous()
            r_l = torch.cat([g[1] for g in gathered], dim=0).contiguous()
            rw_l = torch.cat([g[2] for g in gathered], dim=0).contiguous()
            g_l = torch.cat([g[3] for g in gathered], dim=0).contiguous()
            torch.save({"X": X_l, "route_ids": r_l, "route_weights": rw_l, "g_tok": g_l}, args.out_dir / f"layer_{lid:02d}.pt")
            if lid == 0:
                n_kept = int(X_l.shape[0])
            del X_l, r_l, rw_l, g_l, gathered
    dist.barrier()
    if rank == 0:
        print(f"[Pass A] DONE in {time.perf_counter()-t_a:.1f}s | kept_tokens/layer={n_kept:,} -> {args.out_dir}", flush=True)

    # ------------------------------------------------------------------
    # Pass B: Native-Teacher End-to-End Output Fisher Diagonal E[(dL/dy_routed)^2] ([40, 5120])
    # ------------------------------------------------------------------
    if not args.skip_fisher:
        t_b = time.perf_counter()
        n_need = world * args.fisher_batches
        bos_sids = []
        if rank == 0:
            for sid in range(32768):
                pt_p = args.teacher_dir / f"short_{sid:05d}.pt"
                if not pt_p.is_file():
                    continue
                d = torch.load(pt_p, map_location="cpu", weights_only=True)
                if int(d["input_ids"][0].item()) == TOK_BOS:
                    bos_sids.append(sid)
                    if len(bos_sids) >= n_need:
                        break
            assert len(bos_sids) == n_need, f"Found only {len(bos_sids)} BOS-clean short seqs"
        sid_t = torch.tensor(bos_sids if rank == 0 else [0] * n_need, dtype=torch.int64, device=dev)
        dist.broadcast(sid_t, src=0, group=ep_group)
        bos_sids = sid_t.cpu().tolist()

        fisher_y = torch.zeros((40, model.cfg.dim), dtype=torch.float64, device=dev)
        tok_cnt_f = torch.zeros((1,), dtype=torch.float64, device=dev)
        step_state = TrellisMoEStepState(enabled=False, scales_enabled=False)

        for p in model.parameters():
            p.requires_grad_(False)

        for b_idx in range(args.fisher_batches):
            sid = bos_sids[b_idx * world + rank]
            d = torch.load(args.teacher_dir / f"short_{sid:05d}.pt", map_location="cpu", weights_only=True)
            in_ids = d["input_ids"].unsqueeze(0)
            B, S = in_ids.shape
            T = B * S
            raw = np.fromfile(str(args.hfinal_dir / f"short_{sid:05d}.bf16"), dtype=np.uint16)
            h_t_flat = torch.from_numpy(raw).view(torch.bfloat16).reshape(S - 1, model.cfg.dim).to(dev)
            roles_gpu = torch.from_numpy(classify_target_roles_fast(in_ids[0].numpy())).to(dev)
            hashes = model.hasher.hash_ids(in_ids)
            engram_embs = {
                lid: tbl.lookup_to_device(hashes[:, :, model.cfg.engram_layer_ids.index(lid), :], dev)
                for lid, tbl in model.engram_tables.items()
            }

            with torch.no_grad():
                h = F.embedding(in_ids.long(), model.embed_w_cpu).to(dev).unsqueeze(2).repeat(1, 1, model.cfg.hc_mult, 1)
                pre_mix = h.new_zeros(B, S, model.cfg.hc_mult, dtype=torch.float32)
                pre_mix[:, :, 0] = 1.0
                shared_snaps: list[dict[str, Any]] = []
                routing_meta: list[tuple] = []
                shared_state: dict[str, Any] = {}
                for lid, layer in enumerate(model.layers):
                    model._h_in_gpu[lid][:T].copy_(h.reshape(T, model.cfg.hc_mult, model.cfg.dim))
                    model._pre_mix_gpu[lid][:T].copy_(pre_mix.reshape(T, model.cfg.hc_mult))
                    h_mid, _, x_moe_in, _ = layer._run_attn_block(
                        h, pre_mix, engram_embs.get(lid), model.freqs_swa, model.freqs_comp, shared_state,
                        is_backward_recompute=False,
                    )
                    shared_snaps.append({k: shared_state[k] for k in ("compress_kv", "topk_idxs", "index_k", "candidates") if k in shared_state})
                    x_flat = x_moe_in.reshape(T, model.cfg.dim)
                    model._x_orig_gpu[lid][:T].copy_(x_flat)
                    indices, route_w = layer.route_tokens(x_flat)
                    y_routed_flat, r_meta, _ = _stage_bvt4_moe_forward_only(
                        x_flat, indices, route_w, layer.expert_store, ep_group, world,
                        None, None, return_x_packed=True,
                    )
                    routing_meta.append(r_meta)
                    model._y_routed_gpu[lid][:T].copy_(y_routed_flat)
                    h, pre_mix, ffn_post_f = layer._run_shared_and_combine(h_mid, x_moe_in, y_routed_flat.view(B, S, model.cfg.dim))
                    model._ffn_post_gpu[lid][:T].copy_(ffn_post_f.reshape(T, model.cfg.hc_mult))

            # Exact Fisher of the teacher's output distribution: sample y ~ p_teacher -> grad = q - e_y = p - e_y!
            # (Using Monte Carlo Fisher `dL_CE(y~p)/dz = p - e_y` gives the EXACT non-zero Fisher diagonal
            #  E[(d log p(y|x) / dy_routed)^2] even when student == teacher where KL gradient would be ~0!)
            h_last = h.detach().requires_grad_(True)
            pm_last = pre_mix.detach().requires_grad_(True)
            h_out = _ste_rmsnorm(torch.sum(pm_last.unsqueeze(-1) * h_last.float(), dim=2).to(h_last.dtype), model.norm_w, model.cfg.norm_eps)
            h_pred = h_out[:, :-1, :].reshape(-1, model.cfg.dim)
            n_pos = int(h_pred.shape[0])
            d_h_pred = torch.empty_like(h_pred)

            is_prm = roles_gpu <= 2
            is_asst = (roles_gpu == 3) | (roles_gpu == 4)
            w_pos = torch.full((n_pos,), 1.5, dtype=torch.float32, device=dev)
            w_pos[is_prm] = 0.45
            w_pos[is_asst] = 2.5
            w_pos = (w_pos / 1.40).sqrt()  # sqrt so squaring d_y_routed weights Fisher by w_pos!

            gen = torch.Generator(device=dev).manual_seed(20261230 + sid)
            with torch.no_grad():
                for s0 in range(0, n_pos, 512):
                    s1 = min(s0 + 512, n_pos)
                    z = F.linear(h_pred[s0:s1].to(torch.bfloat16), model.head_w).float()
                    p = F.softmax(z, dim=-1)
                    y_samp = torch.multinomial(p, num_samples=1, generator=gen)  # [chunk, 1]
                    d_z = p
                    d_z.scatter_add_(1, y_samp, -torch.ones_like(y_samp, dtype=torch.float32))
                    d_z.mul_(w_pos[s0:s1].unsqueeze(1))
                    d_h_pred[s0:s1] = torch.matmul(d_z.to(torch.bfloat16), model.head_w).to(d_h_pred.dtype)
                    del z, p, y_samp, d_z

            d_h_out = torch.zeros_like(h_out)
            d_h_out[:, :-1, :] = d_h_pred.view(B, S - 1, model.cfg.dim)
            torch.autograd.backward([h_out], [d_h_out])
            d_h = h_last.grad.detach()
            d_pre_mix = pm_last.grad.detach()
            del h_last, pm_last, h_out, h_pred, d_h_pred, d_h_out, h_t_flat

            for lid in range(39, -1, -1):
                layer = model.layers[lid]
                x_orig_l = model._x_orig_gpu[lid][:T]
                x_packed_l = model._x_packed_gpu[lid][:T]
                y_out_l = model._y_routed_gpu[lid][:T]
                ffn_post_l = model._ffn_post_gpu[lid][:T].view(B, S, model.cfg.hc_mult)
                d_y_routed = (d_h.float() * ffn_post_l.unsqueeze(-1)).sum(dim=2).reshape(T, model.cfg.dim)
                fisher_y[lid].add_(d_y_routed.double().pow(2).sum(dim=0))
                del ffn_post_l

                rm_l = routing_meta[lid]
                routing_meta[lid] = ()
                d_x_moe = _stage_bvt4_moe_backward_and_step(
                    x_orig_l, x_packed_l, y_out_l, d_y_routed, rm_l, layer.expert_store,
                    step_state, ep_group, world, None, None, fp8_grad_a2a=False, return_d_wts=False,
                ).view(B, S, model.cfg.dim)
                del d_y_routed, rm_l

                h_in = model._h_in_gpu[lid][:T].view(B, S, model.cfg.hc_mult, model.cfg.dim).detach().requires_grad_(True)
                pm_in = model._pre_mix_gpu[lid][:T].view(B, S, model.cfg.hc_mult).detach().requires_grad_(True)
                h_mid, _, x_moe_in, _ = layer._run_attn_block(
                    h_in, pm_in, engram_embs.get(lid), model.freqs_swa, model.freqs_comp, shared_snaps[lid],
                    is_backward_recompute=True,
                )
                h_out_l, ffn_pre_l, _ = layer._run_shared_and_combine(h_mid, x_moe_in, y_out_l.view(B, S, model.cfg.dim))
                torch.autograd.backward([h_out_l, ffn_pre_l, x_moe_in], [d_h, d_pre_mix, d_x_moe])
                d_h = h_in.grad.detach()
                d_pre_mix = pm_in.grad.detach()
                shared_snaps[lid] = {}
                del h_in, pm_in, h_mid, x_moe_in, h_out_l, ffn_pre_l, d_x_moe

            tok_cnt_f += float(n_pos)
            if rank == 0:
                print(f"[Pass B] Native-Teacher Exact Fisher batch {b_idx+1}/{args.fisher_batches} done ({time.perf_counter()-t_b:.1f}s)", flush=True)

        dist.all_reduce(fisher_y, op=dist.ReduceOp.SUM, group=ep_group)
        dist.all_reduce(tok_cnt_f, op=dist.ReduceOp.SUM, group=ep_group)
        if rank == 0:
            f_mean = (fisher_y / tok_cnt_f.clamp_min(1.0)).float().cpu()
            med = f_mean.median(dim=1, keepdim=True).values.clamp_min(1e-18)
            gamma_y = (f_mean / med).clamp(0.25, 4.0)
            torch.save({
                "fisher_y_raw": f_mean,
                "gamma_y_clamped": gamma_y,
                "total_tokens": int(tok_cnt_f.item()),
                "method": "exact_mc_teacher_fisher_y_sim_p",
            }, args.out_dir / "output_fisher_y.pt")
            p95_p05 = float((f_mean.quantile(0.95, dim=1) / f_mean.quantile(0.05, dim=1).clamp_min(1e-18)).median().item())
            print(
                f"[Pass B] DONE in {time.perf_counter()-t_b:.1f}s | {int(tok_cnt_f.item()):,} tok | "
                f"median channel Fisher p95/p05 ratio = {p95_p05:.2f}x -> saved output_fisher_y.pt!",
                flush=True,
            )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
