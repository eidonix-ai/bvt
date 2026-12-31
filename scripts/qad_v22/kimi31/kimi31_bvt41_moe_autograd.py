#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SM120 Rooftop Packed-Codes TP=8 (`I_loc=384`) BVT v4.1 (`HYB-E4M3`) SiTU MoE Autograd Engine for Kimi-K3.1-Pro.

0-ULP FLARE Scale Parity Alignment (`PTQ == QAD == FLARE Bvt33Pair8kNativeTPMoE`, `sfb=127`):
  - Weight alphabet: frozen `dev/v4` `HYB-E4M3` (`P1_8K_D2`, SHA-256 `40a28527...`, `hyb_n32k64`, `hash_msb_d2`).
  - Packed-codes GPU-resident storage (`~38 GiB/GPU` at EP=16 across 92 layers) unpacked on-the-fly per layer in
    1 launch via `libbvt4_batched_unpack.so::bvt4_unpack_batched_bf16_cuda`.
  - **0-ULP Raw-E4M3 FLARE Scale Parity**: stores `w1_rs_flare_base` `[8, n_local, 768]` and `w2_rs_flare_base`
    `[8, n_local, 3584]` directly in raw-E4M3 (`sfb=127`) domain with `FLARE_RS_MIN = 1.0e-7` (safe for Kimi-K3.1-Pro
    L01..L04/L24/L36 subnormal `w1/w3` rows down to `9.88e-7`, strictly above `FP16_MIN_SUBNORMAL=5.96e-8`!).
    Both forward dequant and `export_fp16_scales()` quantize `(base * gain).clamp(min=1e-7).to(torch.float16)`,
    eliminating ALL double-rounding between PTQ, QAD, and FLARE serving!
  - Exact `H128 + K32_PERM + MXFP8 (bs=32)` activation quantization on `x_lat` (`H=3584`, `3696 B/tok` EP AllToAll)
    AND fused SM120 warp-butterfly `SiTU + H128 + K32_PERM + MXFP8 (bs=32, zero 1e-4 floor)` via
    `libkimi31_butterfly_cuda.so` (`I_loc = 384 = 3 x 128` -> exact per-TP8-rank invariance in 1 kernel!).
"""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from safetensors import safe_open

for _p in (
    str(Path(__file__).resolve().parent),
    "/data/kimi31_bvt_hyb_int8",
    "/data/bvt4_ds41_245bpw/scripts",
    "/data/trellismx-1214-250bpw-v8-onpolicy/src",
    "/data/prq3-moe-qad/src",
    "/data/ssd2/prq3-moe-qad/src",
):
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)

from bvt4_codec import (
    BVT4_RATE_IDS,
    BVT4_RATE_SPECS,
    CANON_LUT_SHA256,
    P1_8K_D2_INV_RMS,
    P1_8K_D2_RMS,
    P1_8K_D2_U16,
)
from bvt4_rooftop_kernels import (
    fused_h128_k32_inv,
    fused_h128_k32_mxfp8_pack,
)
from kimi31_common import H_MOE, I_FULL, NUM_EXPERTS, situ_and_grads_f32, situ_f32

TP_SIZE = 8
I_LOC = I_FULL // TP_SIZE  # 384 = 3 * 128
FLARE_RS_MIN = 1.0e-7

_BATCHED_UNPACK_SO = Path("/data/bvt4_ds41_245bpw/scripts/libbvt4_batched_unpack.so")
_KIMI31_BUTTERFLY_SO = Path("/data/bvt4_ds41_245bpw/scripts/libkimi31_butterfly_cuda.so")
_BATCHED_UNPACK_LIB: Optional[ctypes.CDLL] = None
_KIMI31_BUTTERFLY_LIB: Optional[ctypes.CDLL] = None
_DEV_LUT_U16: Dict[int, torch.Tensor] = {}


def _get_batched_unpack_lib() -> ctypes.CDLL:
    global _BATCHED_UNPACK_LIB
    if _BATCHED_UNPACK_LIB is None:
        lib = ctypes.CDLL(str(_BATCHED_UNPACK_SO))
        lib.bvt4_unpack_batched_bf16_cuda.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64,
            ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.bvt4_unpack_batched_bf16_cuda.restype = ctypes.c_int
        _BATCHED_UNPACK_LIB = lib
    return _BATCHED_UNPACK_LIB


def _get_kimi31_butterfly_lib() -> ctypes.CDLL:
    global _KIMI31_BUTTERFLY_LIB
    if _KIMI31_BUTTERFLY_LIB is None:
        if not _KIMI31_BUTTERFLY_SO.is_file():
            raise RuntimeError(f"Missing required fused CUDA library: {_KIMI31_BUTTERFLY_SO}")
        lib = ctypes.CDLL(str(_KIMI31_BUTTERFLY_SO))
        lib.situ_fwht128_k32_qdq_fwd_cuda.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.situ_fwht128_k32_qdq_fwd_cuda.restype = ctypes.c_int
        lib.situ_fwht128_k32_bwd_cuda.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.situ_fwht128_k32_bwd_cuda.restype = ctypes.c_int
        _KIMI31_BUTTERFLY_LIB = lib
    return _KIMI31_BUTTERFLY_LIB


def _get_lut_u16_gpu(device: torch.device) -> torch.Tensor:
    idx = int(device.index or 0)
    if idx not in _DEV_LUT_U16:
        _DEV_LUT_U16[idx] = torch.from_numpy(P1_8K_D2_U16.copy()).to(device=device).contiguous()
    return _DEV_LUT_U16[idx]


@torch.no_grad()
def mxfp8_unpack_dispatch(packed_u8: torch.Tensor, K: int) -> torch.Tensor:
    """Unpack `[M, K + K//32]` uint8 (`E4M3FN` + `UE8M0`) -> `[M, K]` BF16."""
    M = int(packed_u8.shape[0])
    if M == 0:
        return torch.empty((0, K), dtype=torch.bfloat16, device=packed_u8.device)
    q_f32 = packed_u8[:, :K].contiguous().view(torch.float8_e4m3fn).float().view(M, K // 32, 32)
    exp_i32 = packed_u8[:, K:].to(torch.int32)
    sc_f32 = (exp_i32 << 23).view(torch.float32)  # exact UE8M0 -> 2^(exp - 127)
    return (q_f32 * sc_f32.unsqueeze(-1)).reshape(M, K).to(torch.bfloat16)


def _safe_grouped_mm_fwd(X: torch.Tensor, W_nk: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    if X.shape[0] == 0:
        return torch.empty((0, W_nk.shape[1]), dtype=torch.bfloat16, device=X.device)
    return torch.nn.functional.grouped_mm(X.contiguous(), W_nk.transpose(1, 2), offs=offs)


def _safe_grouped_mm_dx(dY: torch.Tensor, W_nk: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    if dY.shape[0] == 0:
        return torch.empty((0, W_nk.shape[2]), dtype=torch.bfloat16, device=dY.device)
    return torch.nn.functional.grouped_mm(dY.contiguous(), W_nk.contiguous(), offs=offs)


def _ep_exchange_routing(
    indices: torch.Tensor,
    n_experts: int,
    n_local: int,
    ep_group,
    ep_world: int,
) -> Tuple[torch.Tensor, torch.Tensor, List[int], List[int], torch.Tensor, torch.Tensor, List[int]]:
    T, K_top = indices.shape
    device = indices.device
    flat_e = indices.reshape(-1).to(torch.int64)
    send_perm = torch.argsort(flat_e, stable=True)
    tok_of_send_perm = torch.div(send_perm, K_top, rounding_mode="floor")

    send_counts_e = torch.bincount(flat_e, minlength=n_experts).to(torch.int64).view(ep_world, n_local)
    if ep_world > 1:
        recv_counts_e = torch.empty_like(send_counts_e)
        dist.all_to_all_single(recv_counts_e, send_counts_e, group=ep_group)
    else:
        recv_counts_e = send_counts_e

    send_splits_list = send_counts_e.sum(dim=1).cpu().tolist()
    recv_splits_list = recv_counts_e.sum(dim=1).cpu().tolist()
    local_counts_t = recv_counts_e.sum(dim=0)
    local_counts_list = local_counts_t.cpu().tolist()
    offs = torch.cumsum(local_counts_t, dim=0).to(torch.int32)

    recv_counts_flat = recv_counts_e.reshape(-1)
    loc_ids_grid = torch.arange(n_local, device=device, dtype=torch.int64).repeat(ep_world)
    recv_loc_e = torch.repeat_interleave(loc_ids_grid, recv_counts_flat)
    recv_perm = torch.argsort(recv_loc_e, stable=True)
    return send_perm, tok_of_send_perm, send_splits_list, recv_splits_list, recv_perm, offs, local_counts_list


def _a2a_dispatch(
    x_send: torch.Tensor,
    recv_splits: List[int],
    send_splits: List[int],
    ep_group,
    ep_world: int,
) -> torch.Tensor:
    if ep_world == 1:
        return x_send
    total_recv = sum(recv_splits)
    out_shape = (total_recv, *x_send.shape[1:])
    x_recv = torch.empty(out_shape, dtype=x_send.dtype, device=x_send.device)
    dist.all_to_all_single(
        x_recv, x_send.contiguous(),
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
        group=ep_group,
    )
    return x_recv


def _segmented_row_dot_f32(a_bf16: torch.Tensor, b_bf16: torch.Tensor, offs: torch.Tensor, n_local: int) -> torch.Tensor:
    dev = a_bf16.device
    D = int(a_bf16.shape[1])
    out = torch.zeros((n_local, D), dtype=torch.float32, device=dev)
    if a_bf16.shape[0] == 0:
        return out
    offs_cpu = offs.cpu().tolist()
    prev = 0
    for e in range(n_local):
        end = int(offs_cpu[e])
        if end > prev:
            out[e] = (a_bf16[prev:end].float() * b_bf16[prev:end].float()).sum(dim=0)
        prev = end
    return out


@torch.no_grad()
def fused_situ_h128_k32_mxfp8_qdq_fwd(pgu_bf16: torch.Tensor) -> torch.Tensor:
    """Exact Kimi SiTU + per-TP8-rank (`I_loc=384 = 3x128`) H128 + K32_PERM + MXFP8(bs=32) QDQ -> `[R, 3072]` BF16."""
    R = int(pgu_bf16.shape[0])
    if R == 0:
        return torch.empty((0, I_FULL), dtype=torch.bfloat16, device=pgu_bf16.device)
    lib = _get_kimi31_butterfly_lib()
    if lib is not None and pgu_bf16.dtype == torch.bfloat16:
        out = torch.empty((R, I_FULL), dtype=torch.bfloat16, device=pgu_bf16.device)
        pc = pgu_bf16.contiguous()
        st = torch.cuda.current_stream(pgu_bf16.device).cuda_stream
        rc = lib.situ_fwht128_k32_qdq_fwd_cuda(pc.data_ptr(), out.data_ptr(), R, I_FULL, st)
        assert rc == 0, f"situ_fwht128_k32_qdq_fwd_cuda rc={rc}"
        return out
    # PyTorch fallback (zero 1e-4 floor!)
    mid_bf = situ_f32(pgu_bf16[:, :I_FULL], pgu_bf16[:, I_FULL:]).to(torch.bfloat16)
    p = fused_h128_k32_mxfp8_pack(mid_bf)
    return mxfp8_unpack_dispatch(p, I_FULL)


@torch.no_grad()
def fused_situ_h128_k32_mxfp8_bwd(
    pgu_bf16: torch.Tensor,
    d_mid_q_bf16: torch.Tensor,
) -> torch.Tensor:
    """Exact backward through per-TP8-rank H128 + K32_PERM + SiTU -> `d_pgu [R, 6144]` BF16."""
    R = int(pgu_bf16.shape[0])
    if R == 0:
        return torch.empty_like(pgu_bf16)
    lib = _get_kimi31_butterfly_lib()
    if lib is not None and pgu_bf16.dtype == torch.bfloat16 and d_mid_q_bf16.dtype == torch.bfloat16:
        mid_tmp = torch.empty((R, I_FULL), dtype=torch.bfloat16, device=pgu_bf16.device)
        d_pgu = torch.empty_like(pgu_bf16)
        dw_dummy = torch.empty((1,), dtype=torch.float32, device=pgu_bf16.device)
        st = torch.cuda.current_stream(pgu_bf16.device).cuda_stream
        rc = lib.situ_fwht128_k32_bwd_cuda(
            pgu_bf16.contiguous().data_ptr(),
            d_mid_q_bf16.contiguous().data_ptr(),
            mid_tmp.data_ptr(),
            d_pgu.data_ptr(),
            dw_dummy.data_ptr(),
            R, I_FULL, 0, st,
        )
        assert rc == 0, f"situ_fwht128_k32_bwd_cuda rc={rc}"
        return d_pgu
    d_mid_raw = fused_h128_k32_inv(d_mid_q_bf16)
    _, d_g, d_u = situ_and_grads_f32(pgu_bf16[:, :I_FULL], pgu_bf16[:, I_FULL:])
    return torch.cat([
        (d_mid_raw.float() * d_g).to(torch.bfloat16),
        (d_mid_raw.float() * d_u).to(torch.bfloat16),
    ], dim=1)


class Kimi31Bvt41LayerExpertStore(nn.Module):
    """GPU-resident packed-codes TP=8 (`I_loc=384`) BVT v4.1 (`HYB-E4M3`) store with **0-ULP FLARE scale parity**."""

    def __init__(self, layer_id: int, ep_rank: int, ep_world: int, device: torch.device):
        super().__init__()
        assert NUM_EXPERTS % ep_world == 0
        self.layer_id = int(layer_id)
        self.ep_rank = int(ep_rank)
        self.ep_world = int(ep_world)
        self.n_local = NUM_EXPERTS // ep_world
        self.e0 = self.ep_rank * self.n_local
        self.e1 = self.e0 + self.n_local
        self.device = device

        self.s_bits_map: Dict[int, int] = {}
        self.s_bits_packed: int = 0
        self.shard_meta: Dict[str, str] = {}
        self.w1_rate_ids: List[int] = []
        self.w2_rate_ids: List[int] = []

        self.w1_codes_all: List[Optional[torch.Tensor]] = [None] * TP_SIZE
        self.w2_codes_all: List[Optional[torch.Tensor]] = [None] * TP_SIZE
        self.w1_offs_gpu: List[Optional[torch.Tensor]] = [None] * TP_SIZE
        self.w2_offs_gpu: List[Optional[torch.Tensor]] = [None] * TP_SIZE
        self.w1_rates_gpu: Optional[torch.Tensor] = None
        self.w2_rates_gpu: Optional[torch.Tensor] = None

        # Base scales stored DIRECTLY in raw-E4M3 FLARE (`sfb=127`) FP16 domain -> mathematical 0-ULP parity + 50% VRAM!
        self.register_buffer("w1_rs_flare_base", torch.ones((TP_SIZE, self.n_local, 2 * I_LOC), dtype=torch.float16, device=device))
        self.register_buffer("w2_rs_flare_base", torch.ones((TP_SIZE, self.n_local, H_MOE), dtype=torch.float16, device=device))
        self.w1_gain = nn.Parameter(torch.ones((TP_SIZE, self.n_local, 2 * I_LOC), dtype=torch.float32, device=device))
        self.w2_gain = nn.Parameter(torch.ones((TP_SIZE, self.n_local, H_MOE), dtype=torch.float32, device=device))

    @torch.no_grad()
    def load_from_sidecar(self, sidecar_dir: Path) -> None:
        dev = self.device
        e0, e1 = self.e0, self.e1
        n_sb_1 = (2 * I_LOC // 32) * (H_MOE // 64)
        n_sb_2 = (H_MOE // 32) * (I_LOC // 64)

        for r in range(TP_SIZE):
            p = sidecar_dir / f"layer-{self.layer_id:03d}-rank-{r}.safetensors"
            with safe_open(str(p), framework="pt", device="cpu") as fh:
                meta = fh.metadata() or {}
                assert meta.get("tile_layout") == "hyb_n32k64", f"Bad tile_layout in {p}: {meta.get('tile_layout')}"
                assert meta.get("sign_xor_mode") == "hash_msb_d2", f"Bad sign_xor_mode in {p}: {meta.get('sign_xor_mode')}"
                assert meta.get("lut_plane1_sha256") == CANON_LUT_SHA256, f"LUT SHA mismatch in {p}"
                assert meta.get("alphabet", "e4m3") == "e4m3", f"Expected e4m3 alphabet in {p}, got {meta.get('alphabet')}"
                assert meta.get("codec_contract", "bvt_pair_e4m3_v1") == "bvt_pair_e4m3_v1", f"Bad contract in {p}"
                r_ids = [int(x) for x in meta["rate_ids"].split(",")]
                r_sbs = [int(x) for x in meta["rate_s_bits"].split(",")]
                s_map = {rid: sb for rid, sb in zip(r_ids, r_sbs)}
                if r == 0:
                    self.s_bits_map = s_map
                    self.shard_meta = dict(meta)
                    sbp = 0
                    for rid, sb in s_map.items():
                        sbp |= (int(sb) & 0xF) << (int(rid) * 4)
                    self.s_bits_packed = sbp
                else:
                    assert s_map == self.s_bits_map

                w1r = fh.get_tensor("w1_expert_rates").to(torch.int64).tolist()
                w2r = fh.get_tensor("w2_expert_rates").to(torch.int64).tolist()
                w1o = fh.get_tensor("w1_expert_offsets").to(torch.int64).tolist()
                w2o = fh.get_tensor("w2_expert_offsets").to(torch.int64).tolist()
                w1c = fh.get_tensor("w1_codes")
                w2c = fh.get_tensor("w2_codes")
                w1rs_raw = fh.get_tensor("w1_row_scales")[e0:e1].to(torch.float16).to(dev)
                w2rs_raw = fh.get_tensor("w2_row_scales")[e0:e1].to(torch.float16).to(dev)
                if meta.get("row_scale_domain") == "raw_e4m3_sfb127":
                    w1rs_fl = w1rs_raw.float()
                    w2rs_fl = w2rs_raw.float()
                else:
                    w1rs_fl = (w1rs_raw.float() * float(P1_8K_D2_INV_RMS)).clamp(min=FLARE_RS_MIN).to(torch.float16).float()
                    w2rs_fl = (w2rs_raw.float() * float(P1_8K_D2_INV_RMS)).clamp(min=FLARE_RS_MIN).to(torch.float16).float()

            if r == 0:
                self.w1_rate_ids = [int(w1r[e]) for e in range(e0, e1)]
                self.w2_rate_ids = [int(w2r[e]) for e in range(e0, e1)]
                self.w1_rates_gpu = torch.tensor(self.w1_rate_ids, dtype=torch.uint8, device=dev)
                self.w2_rates_gpu = torch.tensor(self.w2_rate_ids, dtype=torch.uint8, device=dev)

            self.w1_rs_flare_base[r].copy_(w1rs_fl)
            self.w2_rs_flare_base[r].copy_(w2rs_fl)
            self.w1_gain.data[r].fill_(1.0)
            self.w2_gain.data[r].fill_(1.0)

            c1_list, o1_list, cur1 = [], [], 0
            c2_list, o2_list, cur2 = [], [], 0
            for loc_i, e in enumerate(range(e0, e1)):
                r1, r2 = self.w1_rate_ids[loc_i], self.w2_rate_ids[loc_i]
                nb1 = n_sb_1 * BVT4_RATE_SPECS[r1].sb_bytes
                nb2 = n_sb_2 * BVT4_RATE_SPECS[r2].sb_bytes
                sl1 = w1c[w1o[e] : w1o[e] + nb1]
                sl2 = w2c[w2o[e] : w2o[e] + nb2]
                assert sl1.numel() == nb1 and sl2.numel() == nb2
                o1_list.append(cur1); c1_list.append(sl1); cur1 += nb1
                o2_list.append(cur2); c2_list.append(sl2); cur2 += nb2
            self.w1_codes_all[r] = torch.cat(c1_list, dim=0).contiguous().to(dev)
            self.w2_codes_all[r] = torch.cat(c2_list, dim=0).contiguous().to(dev)
            self.w1_offs_gpu[r] = torch.tensor(o1_list, dtype=torch.int64, device=dev)
            self.w2_offs_gpu[r] = torch.tensor(o2_list, dtype=torch.int64, device=dev)

    def _eff_rs_flare(self, is_w1: bool, r: int) -> torch.Tensor:
        """0-ULP FLARE raw-E4M3 (`sfb=127`) FP16 row scale directly matching `Bvt33Pair8kNativeTPMoE`."""
        if is_w1:
            return (self.w1_rs_flare_base[r].float() * self.w1_gain.data[r].clamp(min=0.5, max=2.0)).clamp(min=FLARE_RS_MIN).to(torch.float16).float()
        return (self.w2_rs_flare_base[r].float() * self.w2_gain.data[r].clamp(min=0.5, max=2.0)).clamp(min=FLARE_RS_MIN).to(torch.float16).float()

    @torch.no_grad()
    def clamp_gains_(self) -> None:
        self.w1_gain.data.clamp_(min=0.5, max=2.0)
        self.w2_gain.data.clamp_(min=0.5, max=2.0)

    @torch.no_grad()
    def quantize_scales_fp16_(self) -> None:
        """Snap gains strictly to the 0-ULP raw-E4M3 FP16 grid."""
        for base, gain in ((self.w1_rs_flare_base, self.w1_gain), (self.w2_rs_flare_base, self.w2_gain)):
            base_f = base.float()
            rs_q = (base_f * gain.data.clamp(min=0.5, max=2.0)).clamp(min=FLARE_RS_MIN).to(torch.float16).float()
            gain.data.copy_(rs_q / base_f.clamp(min=1e-12))

    @torch.no_grad()
    def export_fp16_scales(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return 0-ULP raw-E4M3 FLARE `(w1_rs_flare_fp16 [8, n_local, 768], w2_rs_flare_fp16 [8, n_local, 3584])` on CPU."""
        w1_out = torch.stack([self._eff_rs_flare(True, r).to(torch.float16) for r in range(TP_SIZE)], dim=0).cpu().contiguous()
        w2_out = torch.stack([self._eff_rs_flare(False, r).to(torch.float16) for r in range(TP_SIZE)], dim=0).cpu().contiguous()
        return w1_out, w2_out

    @torch.no_grad()
    def restore_fp16_scales(self, w1_rs_flare_fp16: torch.Tensor, w2_rs_flare_fp16: torch.Tensor) -> None:
        """0-ULP exact reload of exported raw-E4M3 FP16 scales."""
        w1_f = w1_rs_flare_fp16.to(device=self.device, dtype=torch.float16).float()
        w2_f = w2_rs_flare_fp16.to(device=self.device, dtype=torch.float16).float()
        self.w1_rs_flare_base.copy_(w1_f)
        self.w2_rs_flare_base.copy_(w2_f)
        self.w1_gain.data.fill_(1.0)
        self.w2_gain.data.fill_(1.0)

    @torch.no_grad()
    def dequant_w13_bf16(self) -> torch.Tensor:
        out = torch.empty((self.n_local, 2 * I_FULL, H_MOE), dtype=torch.bfloat16, device=self.device)
        lib = _get_batched_unpack_lib()
        lut = _get_lut_u16_gpu(self.device)
        st = torch.cuda.current_stream(self.device).cuda_stream
        stride_e = 2 * I_FULL * H_MOE
        for r in range(TP_SIZE):
            rs_s = self._eff_rs_flare(True, r).contiguous()
            rc = lib.bvt4_unpack_batched_bf16_cuda(
                self.w1_codes_all[r].data_ptr(), self.w1_offs_gpu[r].data_ptr(),
                self.w1_rates_gpu.data_ptr(), rs_s.data_ptr(), lut.data_ptr(), out.data_ptr(),
                self.n_local, 2 * I_LOC, H_MOE, r * I_LOC, 0, H_MOE, stride_e,
                self.s_bits_packed, I_FULL, st,
            )
            assert rc == 0, f"bvt4_unpack W1 r={r} rc={rc}"
        return out

    @torch.no_grad()
    def dequant_w2_bf16(self) -> torch.Tensor:
        out = torch.empty((self.n_local, H_MOE, I_FULL), dtype=torch.bfloat16, device=self.device)
        lib = _get_batched_unpack_lib()
        lut = _get_lut_u16_gpu(self.device)
        st = torch.cuda.current_stream(self.device).cuda_stream
        stride_e = H_MOE * I_FULL
        for r in range(TP_SIZE):
            rs_s = self._eff_rs_flare(False, r).contiguous()
            rc = lib.bvt4_unpack_batched_bf16_cuda(
                self.w2_codes_all[r].data_ptr(), self.w2_offs_gpu[r].data_ptr(),
                self.w2_rates_gpu.data_ptr(), rs_s.data_ptr(), lut.data_ptr(), out.data_ptr(),
                self.n_local, H_MOE, I_LOC, 0, r * I_LOC, I_FULL, stride_e,
                self.s_bits_packed, 0, st,
            )
            assert rc == 0, f"bvt4_unpack W2 r={r} rc={rc}"
        return out

    @torch.no_grad()
    def dequant_w2_rank_bf16(self, r: int) -> torch.Tensor:
        """Unpack single TP8 rank `r` of W2 -> `[n_local, 3584, 384]` BF16 for exact per-rank W2 scale grads."""
        out = torch.empty((self.n_local, H_MOE, I_LOC), dtype=torch.bfloat16, device=self.device)
        lib = _get_batched_unpack_lib()
        lut = _get_lut_u16_gpu(self.device)
        st = torch.cuda.current_stream(self.device).cuda_stream
        rs_s = self._eff_rs_flare(False, r).contiguous()
        rc = lib.bvt4_unpack_batched_bf16_cuda(
            self.w2_codes_all[r].data_ptr(), self.w2_offs_gpu[r].data_ptr(),
            self.w2_rates_gpu.data_ptr(), rs_s.data_ptr(), lut.data_ptr(), out.data_ptr(),
            self.n_local, H_MOE, I_LOC, 0, 0, I_LOC, H_MOE * I_LOC,
            self.s_bits_packed, 0, st,
        )
        assert rc == 0, f"bvt4_unpack W2 rank={r} rc={rc}"
        return out


class _Kimi31Bvt41MoEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_lat: torch.Tensor,         # [T, 3584] BF16
        topk_ids: torch.Tensor,      # [T, 16] int64/int32
        topk_weights: torch.Tensor,  # [T, 16] float32/bf16
        w1_gain: torch.Tensor,       # [8, n_local, 768]
        w2_gain: torch.Tensor,       # [8, n_local, 3584]
        store: Kimi31Bvt41LayerExpertStore,
        ep_group,
        ep_world: int,
    ) -> torch.Tensor:
        T, _ = x_lat.shape
        n_local = store.n_local
        send_perm, tok_of_send_perm, send_splits, recv_splits, recv_perm, offs, _ = _ep_exchange_routing(
            topk_ids, n_local * ep_world, n_local, ep_group, ep_world
        )
        flat_w = topk_weights.reshape(-1).float()
        w_recv = _a2a_dispatch(flat_w[send_perm], recv_splits, send_splits, ep_group, ep_world)
        w_sorted = w_recv[recv_perm].contiguous()
        del w_recv

        # Exact H128 + K32_PERM + MXFP8(bs=32) on x_lat (3696 B/tok EP AllToAll!)
        x_packed = fused_h128_k32_mxfp8_pack(x_lat.to(torch.bfloat16))
        x_recv_p = _a2a_dispatch(x_packed[tok_of_send_perm], recv_splits, send_splits, ep_group, ep_world)
        x_sorted_p = x_recv_p[recv_perm].contiguous()
        del x_packed, x_recv_p

        x_sorted = mxfp8_unpack_dispatch(x_sorted_p, H_MOE)
        w13_bf16 = store.dequant_w13_bf16()
        pgu = _safe_grouped_mm_fwd(x_sorted, w13_bf16, offs)
        del x_sorted, w13_bf16

        mid_q = fused_situ_h128_k32_mxfp8_qdq_fwd(pgu)
        del pgu
        w2_bf16 = store.dequant_w2_bf16()
        y_sorted = _safe_grouped_mm_fwd(mid_q, w2_bf16, offs)
        del mid_q, w2_bf16

        y_weighted = (y_sorted.float() * w_sorted[:, None]).to(torch.bfloat16)
        inv_recv = torch.argsort(recv_perm)
        y_back = _a2a_dispatch(y_weighted[inv_recv], send_splits, recv_splits, ep_group, ep_world)
        del y_weighted

        y_out = torch.zeros((T, H_MOE), dtype=torch.float32, device=x_lat.device)
        y_out.index_add_(0, tok_of_send_perm, y_back.float())
        del y_back

        ctx.store = store
        ctx.ep_group = ep_group
        ctx.ep_world = ep_world
        ctx.send_splits = send_splits
        ctx.recv_splits = recv_splits
        ctx.T = T
        ctx.topk = int(topk_ids.shape[1])
        ctx.save_for_backward(x_sorted_p, w_sorted, send_perm, tok_of_send_perm, recv_perm, inv_recv, offs)
        return y_out.to(x_lat.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_sorted_p, w_sorted, send_perm, tok_of_send_perm, recv_perm, inv_recv, offs = ctx.saved_tensors
        store: Kimi31Bvt41LayerExpertStore = ctx.store
        ep_group, ep_world = ctx.ep_group, ctx.ep_world
        send_splits, recv_splits = ctx.send_splits, ctx.recv_splits
        T, topk = ctx.T, ctx.topk
        n_local = store.n_local
        dev = grad_out.device

        # 1. Dispatch d_y to local experts
        dy_recv = _a2a_dispatch(grad_out.to(torch.bfloat16)[tok_of_send_perm], recv_splits, send_splits, ep_group, ep_world)
        dy_sorted = dy_recv[recv_perm].contiguous()
        del dy_recv
        dy_w = (dy_sorted.float() * w_sorted[:, None]).to(torch.bfloat16)

        # 2. Recompute pgu & mid_q from compact saved x_sorted_p (1.03 bytes/elem!)
        x_sorted = mxfp8_unpack_dispatch(x_sorted_p, H_MOE)
        w13_bf16 = store.dequant_w13_bf16()
        pgu = _safe_grouped_mm_fwd(x_sorted, w13_bf16, offs)
        del x_sorted
        mid_q = fused_situ_h128_k32_mxfp8_qdq_fwd(pgu)

        # 3. Exact per-TP8-rank W2 scale grads + d_mid_q + d_w_sorted
        d_w2_gain = torch.zeros_like(store.w2_gain.data) if ctx.needs_input_grad[4] else None
        d_w_sorted = torch.zeros_like(w_sorted) if ctx.needs_input_grad[2] else None
        d_mid_q = torch.empty_like(mid_q)
        for r in range(TP_SIZE):
            c0, c1 = r * I_LOC, (r + 1) * I_LOC
            w2_r = store.dequant_w2_rank_bf16(r)
            mid_r = mid_q[:, c0:c1].contiguous()
            if d_w2_gain is not None or d_w_sorted is not None:
                y_r = _safe_grouped_mm_fwd(mid_r, w2_r, offs)
                if d_w2_gain is not None:
                    dot_r = _segmented_row_dot_f32(dy_w, y_r, offs, n_local)
                    d_w2_gain[r] = dot_r / store.w2_gain.data[r].clamp(min=1e-4)
                if d_w_sorted is not None:
                    d_w_sorted.add_((dy_sorted.float() * y_r.float()).sum(dim=-1))
                del y_r
            d_mid_q[:, c0:c1] = _safe_grouped_mm_dx(dy_w, w2_r, offs)
            del w2_r
        del dy_w, dy_sorted, mid_q

        # 4. Exact fused warp-butterfly backward through per-TP8-rank H128+K32_PERM + SiTU
        d_pgu = fused_situ_h128_k32_mxfp8_bwd(pgu, d_mid_q)
        del d_mid_q

        # 5. Exact per-TP8-rank W1 scale grads (from d_pgu * pgu, zero dW materialization!)
        d_w1_gain = None
        if ctx.needs_input_grad[3]:
            dot_pgu = _segmented_row_dot_f32(d_pgu, pgu, offs, n_local)
            d_w1_gain = torch.empty_like(store.w1_gain.data)
            for r in range(TP_SIZE):
                c0, c1 = r * I_LOC, (r + 1) * I_LOC
                dot_r = torch.cat([dot_pgu[:, c0:c1], dot_pgu[:, I_FULL + c0 : I_FULL + c1]], dim=1)
                d_w1_gain[r] = dot_r / store.w1_gain.data[r].clamp(min=1e-4)
        del pgu

        # 6. d_x_lat backward through W13 + EP AllToAll + inverse H128+K32_PERM
        d_x_lat = None
        if ctx.needs_input_grad[0]:
            dx_sorted = _safe_grouped_mm_dx(d_pgu, w13_bf16, offs)
            dx_back = _a2a_dispatch(dx_sorted[inv_recv], send_splits, recv_splits, ep_group, ep_world)
            del dx_sorted
            dx_rot = torch.zeros((T, H_MOE), dtype=torch.float32, device=dev)
            dx_rot.index_add_(0, tok_of_send_perm, dx_back.float())
            del dx_back
            d_x_lat = fused_h128_k32_inv(dx_rot).to(grad_out.dtype)
        del d_pgu, w13_bf16

        # 7. d_topk_weights backward (if Wave-2 router is unfrozen)
        d_topk_weights = None
        if d_w_sorted is not None:
            dw_back = _a2a_dispatch(d_w_sorted[inv_recv], send_splits, recv_splits, ep_group, ep_world)
            inv_send = torch.argsort(send_perm)
            d_topk_weights = dw_back[inv_send].reshape(T, topk).to(dtype=ctx.saved_tensors[1].dtype)

        return d_x_lat, None, d_topk_weights, d_w1_gain, d_w2_gain, None, None, None


def kimi31_bvt41_moe_forward(
    x_lat: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    store: Kimi31Bvt41LayerExpertStore,
    ep_group,
    ep_world: int,
) -> torch.Tensor:
    return _Kimi31Bvt41MoEFn.apply(
        x_lat, topk_ids, topk_weights, store.w1_gain, store.w2_gain, store, ep_group, ep_world
    )
