# SPDX-License-Identifier: Apache-2.0
"""Blackwell SM120 HARDWARE-ROOFTOP BVT v4.1 (`bvt_v4_n32k64`) HYB-E4M3 MoE Autograd Engine.

Upgrades over `bvt4_hyb_autograd_rooftop.py`:
  - **0-ULP FLARE Scale Parity Fix (Carbon audit):**
    `Bvt33Pair8kNativeTPMoE` in FLARE (`sfb=127`) multiplies MMA output (`x @ q_e4m3^T`) directly by
    on-disk FP16 `row_scale_flare = fp16(row_scale_unit * P1_8K_D2_INV_RMS)`.
    Previously, QAD rounded `row_scale_unit` to FP16 first and multiplied by `INV_RMS` in FP32,
    introducing a ~0.5 ULP FP16 mismatch at export. Here `_eff_rs_flare()` quantizes
    `((base * gain) * P1_8K_D2_INV_RMS).to(torch.float16).float()` directly in training & eval
    (DS-4.1 `min_flare_rs = 1.415e-4 > 6.10e-5`, zero FP16 subnormals!), and `export_local_packed()`
    writes exact FP16 `w1_rs_flare_r{0,1}` / `w2_rs_flare_r{0,1}` so PTQ == QAD == FLARE at 0 ULP!
"""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

for _p in (
    "/data/bvt41_ds41_252bpw/scripts",
    "/data/bvt4_ds41_245bpw/scripts",
    "/data/bvt33_pair8k/src_ref/trellis_residual",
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
    P1_8K_D2_SHA256,
    P1_8K_D2_U16,
    unpack_n32k64_to_k32,
)
from bvt4_rooftop_kernels import (
    bf16_row_dot,
    dequant_w13_fp8_to_bf16,
    dequant_w2_fp8_to_bf16,
    fused_h128_k32_inv,
    fused_h128_k32_mxfp8_pack,
    fused_swiglu_bwd_and_scale_dot,
    fused_swiglu_h128_k32_qdq_fwd,
    quantize_rowwise_fp8,
)
from trellismx_moe_autograd_v7 import (
    TrellisMoEStepState,
    _a2a_dispatch,
    _ep_exchange_routing,
    _safe_grouped_mm_dw,
    _safe_grouped_mm_dx,
    _safe_grouped_mm_fwd,
    mxfp8_pack_dispatch,
    mxfp8_unpack_dispatch,
)

H_DIM = 5120
I_FULL = 2304
I_LOC = 1152

MOE_GEMM_MODE: str = "bf16"
CACHE_X_RECV_IN_META: bool = True
PACKED_CODES_MODE: bool = False
FP8_FWD_Y_A2A: bool = False

_BATCHED_UNPACK_SO = Path("/data/bvt4_ds41_245bpw/scripts/libbvt4_batched_unpack.so")
_BATCHED_UNPACK_LIB: ctypes.CDLL | None = None
_DEV_LUT_U16: dict[int, torch.Tensor] = {}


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


def _get_lut_u16_gpu(device: torch.device) -> torch.Tensor:
    idx = device.index or 0
    if idx not in _DEV_LUT_U16:
        _DEV_LUT_U16[idx] = torch.tensor(P1_8K_D2_U16, dtype=torch.uint16, device=device).contiguous()
    return _DEV_LUT_U16[idx]


_DEV_SCRATCH: dict[int, dict[str, torch.Tensor]] = {}


def _get_scratch(device: torch.device) -> dict[str, torch.Tensor]:
    idx = device.index or 0
    if idx not in _DEV_SCRATCH:
        with torch.inference_mode(False):
            _DEV_SCRATCH[idx] = {
                "f32_a": torch.empty((H_DIM, H_DIM), dtype=torch.float32, device=device),
            }
    return _DEV_SCRATCH[idx]


def flush_pending_viterbi(step_state: TrellisMoEStepState) -> None:
    step_state.pending_viterbi.clear()


def _scaled_grouped_mm_fwd_rowwise(
    x_bf16: torch.Tensor,
    w_q8: torch.Tensor,
    w_scale: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    if x_bf16.shape[0] == 0:
        return x_bf16.new_empty((0, w_q8.shape[1]), dtype=torch.bfloat16)
    x_q8, x_sc = quantize_rowwise_fp8(x_bf16)
    return F.scaled_grouped_mm(
        x_q8,
        w_q8.transpose(-2, -1),
        x_sc,
        F.ScalingType.RowWise,
        w_scale.unsqueeze(1),
        F.ScalingType.RowWise,
        offs=offs,
        output_dtype=torch.bfloat16,
    )


class Bvt4HybLayerExpertStore(nn.Module):
    """ROOFTOP GPU-resident BVT v4.1 HYB-E4M3 store with 0-ULP FLARE FP16 raw-E4M3 scale parity."""

    def __init__(
        self,
        layer_id: int,
        n_local: int,
        dim: int,
        inter_dim: int,
        device: torch.device,
        *,
        pin_cache: bool = True,
        alloc_masters: bool = False,
    ):
        super().__init__()
        del pin_cache, alloc_masters
        self.layer_id = int(layer_id)
        self.n_local = int(n_local)
        self.dim = int(dim)
        self.inter_dim = int(inter_dim)
        self.device = device
        self.full_weight_qad = False
        self.w1_m = None

        self.gate_up_suh = nn.Parameter(torch.ones((dim,), dtype=torch.float32, device=device), requires_grad=False)
        self.down_svh = nn.Parameter(torch.ones((dim,), dtype=torch.float32, device=device), requires_grad=False)
        self.gate_svh = nn.Parameter(torch.ones((n_local, inter_dim), dtype=torch.float32, device=device), requires_grad=False)
        self.up_svh = nn.Parameter(torch.ones((n_local, inter_dim), dtype=torch.float32, device=device), requires_grad=False)
        self.down_suh = nn.Parameter(torch.ones((n_local, inter_dim), dtype=torch.float32, device=device), requires_grad=False)

        self.w1_rate_ids: list[int] = []
        self.w2_rate_ids: list[int] = []
        self.s_bits_map: dict[int, int] = {r: BVT4_RATE_SPECS[r].s_bits_flagship for r in BVT4_RATE_IDS}
        self.rates: list[str] = []
        self.alphabets: list[str] = []
        self.shard_meta: dict[str, str] = {}

        self.w13_q8: torch.Tensor | None = None
        self.wd_q8: torch.Tensor | None = None
        self.packed_codes_mode: bool = bool(PACKED_CODES_MODE)
        self.s_bits_packed: int = 0
        self.w1_codes_all: list[torch.Tensor | None] = [None, None]
        self.w2_codes_all: list[torch.Tensor | None] = [None, None]
        self.w1_offs_gpu: list[torch.Tensor | None] = [None, None]
        self.w2_offs_gpu: list[torch.Tensor | None] = [None, None]
        self.w1_rates_gpu: torch.Tensor | None = None
        self.w2_rates_gpu: torch.Tensor | None = None

        self.register_buffer("w1_rs_base_r0", torch.ones((n_local, 2 * I_LOC), dtype=torch.float32, device=device))
        self.register_buffer("w1_rs_base_r1", torch.ones((n_local, 2 * I_LOC), dtype=torch.float32, device=device))
        self.register_buffer("w2_rs_base_r0", torch.ones((n_local, H_DIM), dtype=torch.float32, device=device))
        self.register_buffer("w2_rs_base_r1", torch.ones((n_local, H_DIM), dtype=torch.float32, device=device))

        self.w1_gain_r0 = nn.Parameter(torch.ones((n_local, 2 * I_LOC), dtype=torch.float32, device=device))
        self.w1_gain_r1 = nn.Parameter(torch.ones((n_local, 2 * I_LOC), dtype=torch.float32, device=device))
        self.w2_gain_r0 = nn.Parameter(torch.ones((n_local, H_DIM), dtype=torch.float32, device=device))
        self.w2_gain_r1 = nn.Parameter(torch.ones((n_local, H_DIM), dtype=torch.float32, device=device))

        self.stat_flipped_blks = 0
        self.stat_dirty_blks = 0
        self.stat_total_blks = 0
        self.stat_flips_by_rate: dict[str, list[int]] = {"k2": [0, 0], "k3": [0, 0], "k4": [0, 0]}
        self.stat_vit_sec = 0.0

    def _eff_rs_flare(self, is_w1: bool, tp_r: int) -> torch.Tensor:
        """0-ULP FLARE raw-E4M3 (`sfb=127`) FP16 row scale directly matching `Bvt33Pair8kNativeTPMoE`."""
        if is_w1:
            base = self.w1_rs_base_r0 if tp_r == 0 else self.w1_rs_base_r1
            gain = self.w1_gain_r0.data if tp_r == 0 else self.w1_gain_r1.data
        else:
            base = self.w2_rs_base_r0 if tp_r == 0 else self.w2_rs_base_r1
            gain = self.w2_gain_r0.data if tp_r == 0 else self.w2_gain_r1.data
        return ((base * gain) * float(P1_8K_D2_INV_RMS)).to(torch.float16).float().clamp(min=1e-5)

    def _eff_rs(self, is_w1: bool, tp_r: int) -> torch.Tensor:
        return (self._eff_rs_flare(is_w1, tp_r) * float(P1_8K_D2_RMS)).clamp(min=1e-5)

    def _w13_rs_scaled(self) -> torch.Tensor:
        rs1_r0 = self._eff_rs_flare(True, 0)
        rs1_r1 = self._eff_rs_flare(True, 1)
        return torch.cat([rs1_r0[:, :I_LOC], rs1_r1[:, :I_LOC], rs1_r0[:, I_LOC:], rs1_r1[:, I_LOC:]], dim=1).contiguous()

    @torch.no_grad()
    def load_from_bvt32_sidecars(
        self,
        sidecar_dir: Path,
        experts_start: int,
        delta_dir: Path | None = None,
    ) -> None:
        del delta_dir
        sidecar_dir = Path(sidecar_dir)
        e0 = int(experts_start)
        e1 = e0 + self.n_local
        dev = self.device
        self.packed_codes_mode = bool(PACKED_CODES_MODE)
        n_sb_1 = (2 * I_LOC // 32) * (H_DIM // 64)
        n_sb_2 = (H_DIM // 32) * (I_LOC // 64)
        if not self.packed_codes_mode:
            sc = _get_scratch(dev)["f32_a"]
            self.w13_q8 = torch.empty((self.n_local, 2 * I_FULL, H_DIM), dtype=torch.float8_e4m3fn, device=dev)
            self.wd_q8 = torch.empty((self.n_local, H_DIM, I_FULL), dtype=torch.float8_e4m3fn, device=dev)
        else:
            sc = None
            self.w13_q8 = None
            self.wd_q8 = None

        for r in (0, 1):
            p = sidecar_dir / f"layer-{self.layer_id:03d}-rank-{r}.safetensors"
            with safe_open(str(p), framework="pt", device="cpu") as fh:
                meta = fh.metadata() or {}
                assert meta.get("tile_layout") == "hyb_n32k64", f"Bad tile_layout in {p}: {meta.get('tile_layout')}"
                assert meta.get("sign_xor_mode") == "hash_msb_d2", f"Bad sign_xor_mode in {p}: {meta.get('sign_xor_mode')}"
                assert meta.get("lut_plane1_sha256") == CANON_LUT_SHA256, (
                    f"LUT SHA-256 mismatch in {p}: {meta.get('lut_plane1_sha256')} != {CANON_LUT_SHA256}"
                )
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
                w1rs = fh.get_tensor("w1_row_scales")[e0:e1].to(torch.float16).float().to(dev)
                w2rs = fh.get_tensor("w2_row_scales")[e0:e1].to(torch.float16).float().to(dev)
                # Support loading either unit-RMS PTQ sidecars or already-packed raw_e4m3_sfb127 FLARE sidecars!
                if meta.get("row_scale_domain") == "raw_e4m3_sfb127":
                    w1rs = w1rs * float(P1_8K_D2_RMS)
                    w2rs = w2rs * float(P1_8K_D2_RMS)

            if r == 0:
                self.w1_rate_ids = [int(w1r[e]) for e in range(e0, e1)]
                self.w2_rate_ids = [int(w2r[e]) for e in range(e0, e1)]
                self.rates = [BVT4_RATE_SPECS[rid].name for rid in self.w1_rate_ids]
                self.alphabets = ["hyb_e4m3"] * self.n_local
                self.w1_rs_base_r0.copy_(w1rs)
                self.w2_rs_base_r0.copy_(w2rs)
                self.w1_gain_r0.data.fill_(1.0)
                self.w2_gain_r0.data.fill_(1.0)
                if self.packed_codes_mode:
                    self.w1_rates_gpu = torch.tensor(self.w1_rate_ids, dtype=torch.uint8, device=dev)
                    self.w2_rates_gpu = torch.tensor(self.w2_rate_ids, dtype=torch.uint8, device=dev)
            else:
                self.w1_rs_base_r1.copy_(w1rs)
                self.w2_rs_base_r1.copy_(w2rs)
                self.w1_gain_r1.data.fill_(1.0)
                self.w2_gain_r1.data.fill_(1.0)

            if self.packed_codes_mode:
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
            else:
                i0, i1 = r * I_LOC, (r + 1) * I_LOC
                for loc_i, e in enumerate(range(e0, e1)):
                    r1, r2 = self.w1_rate_ids[loc_i], self.w2_rate_ids[loc_i]
                    sb1, sb2 = self.s_bits_map[r1], self.s_bits_map[r2]
                    nb1 = n_sb_1 * BVT4_RATE_SPECS[r1].sb_bytes
                    nb2 = n_sb_2 * BVT4_RATE_SPECS[r2].sb_bytes
                    sl1 = w1c[w1o[e] : w1o[e] + nb1].contiguous().to(dev)
                    sl2 = w2c[w2o[e] : w2o[e] + nb2].contiguous().to(dev)
                    assert sl1.numel() == nb1 and sl2.numel() == nb2

                    q1 = unpack_n32k64_to_k32(sl1, 2 * I_LOC, H_DIM, r1, sb1, out_buf=sc)
                    q1_f8 = (q1 * float(P1_8K_D2_RMS)).to(torch.float8_e4m3fn)
                    if loc_i == 0 and r == 0 and self.layer_id in (0, 20):
                        chk = float((q1_f8.float() * float(P1_8K_D2_INV_RMS) - q1).abs().max().item())
                        assert chk < 1e-6, f"FP8 cache parity error L{self.layer_id}: {chk}"
                    self.w13_q8[loc_i, i0:i1].copy_(q1_f8[:I_LOC])
                    self.w13_q8[loc_i, I_FULL + i0 : I_FULL + i1].copy_(q1_f8[I_LOC:])

                    q2 = unpack_n32k64_to_k32(sl2, H_DIM, I_LOC, r2, sb2, out_buf=sc)
                    self.wd_q8[loc_i, :, i0:i1].copy_((q2 * float(P1_8K_D2_RMS)).to(torch.float8_e4m3fn))
                    del sl1, sl2

    @torch.no_grad()
    def sync_scales_and_coscale_(self) -> None:
        for p in (self.w1_gain_r0, self.w1_gain_r1, self.w2_gain_r0, self.w2_gain_r1):
            p.data.clamp_(min=0.5, max=2.0)

    def reset_microbatch_state(self) -> None:
        pass

    def coupled_replicated_params(self) -> list[nn.Parameter]:
        return []

    def coupled_local_params(self) -> list[nn.Parameter]:
        return [self.w1_gain_r0, self.w1_gain_r1, self.w2_gain_r0, self.w2_gain_r1]

    @torch.no_grad()
    def quantize_scales_fp16_(self) -> None:
        """Snap gains strictly to the 0-ULP FLARE raw-E4M3 FP16 grid."""
        inv_rms = float(P1_8K_D2_INV_RMS)
        rms = float(P1_8K_D2_RMS)
        for base, gain in (
            (self.w1_rs_base_r0, self.w1_gain_r0),
            (self.w1_rs_base_r1, self.w1_gain_r1),
            (self.w2_rs_base_r0, self.w2_gain_r0),
            (self.w2_rs_base_r1, self.w2_gain_r1),
        ):
            rs_flare_q = ((base * gain.data.clamp(min=0.5, max=2.0)) * inv_rms).to(torch.float16).float().clamp(min=1e-5)
            gain.data.copy_((rs_flare_q * rms) / base.clamp(min=1e-6))

    def prefetch_to_gpu(self, stream: torch.cuda.Stream | None = None) -> None:
        del stream
        return None

    @torch.no_grad()
    def export_local_packed(self) -> dict[str, Any]:
        f_w1_0 = self._eff_rs_flare(True, 0).to(torch.float16).cpu().contiguous()
        f_w1_1 = self._eff_rs_flare(True, 1).to(torch.float16).cpu().contiguous()
        f_w2_0 = self._eff_rs_flare(False, 0).to(torch.float16).cpu().contiguous()
        f_w2_1 = self._eff_rs_flare(False, 1).to(torch.float16).cpu().contiguous()
        rms = float(P1_8K_D2_RMS)
        return {
            "format": "bvt41_hyb_n32k64_continuous_scales_0ulp",
            "tile_layout": "hyb_n32k64",
            "sign_xor_mode": "hash_msb_d2",
            "lut_plane1_sha256": P1_8K_D2_SHA256,
            "rate_s_bits_map": dict(self.s_bits_map),
            "w1_rates": list(self.w1_rate_ids),
            "w2_rates": list(self.w2_rate_ids),
            "w1_rs_flare_r0": f_w1_0,
            "w1_rs_flare_r1": f_w1_1,
            "w2_rs_flare_r0": f_w2_0,
            "w2_rs_flare_r1": f_w2_1,
            "w1_rs_r0": (f_w1_0.float() * rms).to(torch.float16).contiguous(),
            "w1_rs_r1": (f_w1_1.float() * rms).to(torch.float16).contiguous(),
            "w2_rs_r0": (f_w2_0.float() * rms).to(torch.float16).contiguous(),
            "w2_rs_r1": (f_w2_1.float() * rms).to(torch.float16).contiguous(),
        }

    @torch.no_grad()
    def restore_local_packed(self, bp: dict[str, Any]) -> None:
        dev = self.device
        rms = float(P1_8K_D2_RMS)
        for base, gain, f_key, u_key in (
            (self.w1_rs_base_r0, self.w1_gain_r0, "w1_rs_flare_r0", "w1_rs_r0"),
            (self.w1_rs_base_r1, self.w1_gain_r1, "w1_rs_flare_r1", "w1_rs_r1"),
            (self.w2_rs_base_r0, self.w2_gain_r0, "w2_rs_flare_r0", "w2_rs_r0"),
            (self.w2_rs_base_r1, self.w2_gain_r1, "w2_rs_flare_r1", "w2_rs_r1"),
        ):
            if f_key in bp:
                rs_saved = bp[f_key].to(device=dev, dtype=torch.float32) * rms
            else:
                rs_saved = bp[u_key].to(device=dev, dtype=torch.float32)
            gain.data.copy_(rs_saved / base.clamp(min=1e-6))

    @torch.no_grad()
    def dequant_w13_bf16(self) -> torch.Tensor:
        out = torch.empty((self.n_local, 2 * I_FULL, H_DIM), dtype=torch.bfloat16, device=self.device)
        if self.packed_codes_mode:
            lib = _get_batched_unpack_lib()
            lut = _get_lut_u16_gpu(self.device)
            st = torch.cuda.current_stream(self.device).cuda_stream
            stride_e = 2 * I_FULL * H_DIM
            for r in (0, 1):
                rs_s = self._eff_rs_flare(True, r).contiguous()
                rc = lib.bvt4_unpack_batched_bf16_cuda(
                    self.w1_codes_all[r].data_ptr(), self.w1_offs_gpu[r].data_ptr(),
                    self.w1_rates_gpu.data_ptr(), rs_s.data_ptr(), lut.data_ptr(), out.data_ptr(),
                    self.n_local, 2 * I_LOC, H_DIM, r * I_LOC, 0, H_DIM, stride_e,
                    self.s_bits_packed, I_FULL, st,
                )
                assert rc == 0, f"bvt4_unpack_batched_bf16_cuda W1 r={r} rc={rc}"
            return out
        assert self.w13_q8 is not None
        dequant_w13_fp8_to_bf16(self.w13_q8, self._w13_rs_scaled(), out)
        return out

    @torch.no_grad()
    def dequant_w2_bf16(self) -> torch.Tensor:
        out = torch.empty((self.n_local, H_DIM, I_FULL), dtype=torch.bfloat16, device=self.device)
        if self.packed_codes_mode:
            lib = _get_batched_unpack_lib()
            lut = _get_lut_u16_gpu(self.device)
            st = torch.cuda.current_stream(self.device).cuda_stream
            stride_e = H_DIM * I_FULL
            for r in (0, 1):
                rs_s = self._eff_rs_flare(False, r).contiguous()
                rc = lib.bvt4_unpack_batched_bf16_cuda(
                    self.w2_codes_all[r].data_ptr(), self.w2_offs_gpu[r].data_ptr(),
                    self.w2_rates_gpu.data_ptr(), rs_s.data_ptr(), lut.data_ptr(), out.data_ptr(),
                    self.n_local, H_DIM, I_LOC, 0, r * I_LOC, I_FULL, stride_e,
                    self.s_bits_packed, 0, st,
                )
                assert rc == 0, f"bvt4_unpack_batched_bf16_cuda W2 r={r} rc={rc}"
            return out
        assert self.wd_q8 is not None
        rs2_r0 = self._eff_rs_flare(False, 0).contiguous()
        rs2_r1 = self._eff_rs_flare(False, 1).contiguous()
        dequant_w2_fp8_to_bf16(self.wd_q8, rs2_r0, rs2_r1, out)
        return out

    @torch.no_grad()
    def accum_scale_grads_from_dots_(
        self,
        dot_g: torch.Tensor,
        dot_u: torch.Tensor,
        dot_d0: torch.Tensor,
        dot_d1: torch.Tensor,
    ) -> None:
        for tp_r, dot_d in ((0, dot_d0), (1, dot_d1)):
            i0, i1 = tp_r * I_LOC, (tp_r + 1) * I_LOC
            g1_param = self.w1_gain_r0 if tp_r == 0 else self.w1_gain_r1
            g2_param = self.w2_gain_r0 if tp_r == 0 else self.w2_gain_r1

            g_w1_gain = torch.cat([dot_g[:, i0:i1], dot_u[:, i0:i1]], dim=1) / g1_param.data.clamp(min=1e-4)
            if g1_param.grad is None:
                g1_param.grad = g_w1_gain
            else:
                g1_param.grad.add_(g_w1_gain)

            g_w2_gain = dot_d / g2_param.data.clamp(min=1e-4)
            if g2_param.grad is None:
                g2_param.grad = g_w2_gain
            else:
                g2_param.grad.add_(g_w2_gain)


Bvt41HybLayerExpertStore = Bvt4HybLayerExpertStore


@torch.no_grad()
def _stage_bvt4_moe_forward_only(
    x_flat: torch.Tensor,
    indices: torch.Tensor,
    route_weights: torch.Tensor,
    store: Bvt4HybLayerExpertStore,
    stage_group,
    ep_world: int,
    next_store: Bvt4HybLayerExpertStore | None,
    prefetch_stream: torch.cuda.Stream | None,
    return_x_packed: bool = False,
) -> tuple[torch.Tensor, tuple, torch.Tensor | None]:
    del next_store, prefetch_stream
    T, H = x_flat.shape
    n_local = store.n_local
    n_experts = n_local * ep_world
    send_perm, tok_of_send_perm, send_splits, recv_splits, recv_perm, offs, local_counts = _ep_exchange_routing(
        indices, n_experts, n_local, stage_group, ep_world
    )
    flat_w = route_weights.reshape(-1).float()
    w_recv = _a2a_dispatch(flat_w[send_perm], recv_splits, send_splits, stage_group, ep_world)
    w_sorted = w_recv[recv_perm].contiguous()
    del w_recv

    x_packed = fused_h128_k32_mxfp8_pack(x_flat)
    x_recv_p = _a2a_dispatch(x_packed[tok_of_send_perm], recv_splits, send_splits, stage_group, ep_world)
    x_sorted_p = x_recv_p[recv_perm].contiguous()
    del x_recv_p
    x_sorted = mxfp8_unpack_dispatch(x_sorted_p, H)

    cached_x_sorted_p = x_sorted_p if (return_x_packed and CACHE_X_RECV_IN_META) else None
    if cached_x_sorted_p is None:
        del x_sorted_p

    use_fp8 = (MOE_GEMM_MODE == "fp8_rowwise") and return_x_packed
    if use_fp8:
        assert store.w13_q8 is not None
        pgu = _scaled_grouped_mm_fwd_rowwise(x_sorted, store.w13_q8, store._w13_rs_scaled(), offs)
    else:
        W13_hat = store.dequant_w13_bf16()
        pgu = _safe_grouped_mm_fwd(x_sorted, W13_hat, offs)
        del W13_hat
    del x_sorted

    mid_q = fused_swiglu_h128_k32_qdq_fwd(pgu)
    del pgu

    if use_fp8:
        assert store.wd_q8 is not None
        y_r0 = _scaled_grouped_mm_fwd_rowwise(
            mid_q[:, :I_LOC].contiguous(), store.wd_q8[:, :, :I_LOC].contiguous(),
            store._eff_rs_flare(False, 0).contiguous(), offs,
        )
        y_r1 = _scaled_grouped_mm_fwd_rowwise(
            mid_q[:, I_LOC:].contiguous(), store.wd_q8[:, :, I_LOC:].contiguous(),
            store._eff_rs_flare(False, 1).contiguous(), offs,
        )
        y_sorted = y_r0 + y_r1
        del y_r0, y_r1
    else:
        Wd_hat = store.dequant_w2_bf16()
        y_sorted = _safe_grouped_mm_fwd(mid_q, Wd_hat, offs)
        del Wd_hat
    del mid_q

    y_weighted = (y_sorted.float() * w_sorted[:, None]).to(torch.bfloat16)
    del y_sorted

    if FP8_FWD_Y_A2A and return_x_packed:
        y_p = mxfp8_pack_dispatch(y_weighted)
        del y_weighted
        y_recv_p = torch.empty_like(y_p)
        y_recv_p[recv_perm] = y_p
        del y_p
        y_back_p = _a2a_dispatch(y_recv_p, send_splits, recv_splits, stage_group, ep_world)
        del y_recv_p
        y_back = mxfp8_unpack_dispatch(y_back_p, H)
        del y_back_p
    else:
        y_recv = torch.empty_like(y_weighted)
        y_recv[recv_perm] = y_weighted
        del y_weighted
        y_back = _a2a_dispatch(y_recv, send_splits, recv_splits, stage_group, ep_world)
        del y_recv
    y_out = torch.zeros((T, H), dtype=torch.float32, device=x_flat.device)
    y_out.index_add_(0, tok_of_send_perm, y_back.float())
    del y_back

    routing_meta = (
        indices, w_sorted, send_perm, tok_of_send_perm, send_splits, recv_splits, recv_perm, offs, local_counts,
        cached_x_sorted_p,
    )
    return y_out.to(torch.bfloat16), routing_meta, (x_packed if return_x_packed else None)


@torch.no_grad()
def _stage_bvt4_moe_backward_and_step(
    x_flat_orig: torch.Tensor,
    x_packed_cached: torch.Tensor,
    y_out_cached: torch.Tensor,
    d_y_out: torch.Tensor,
    routing_meta: tuple,
    store: Bvt4HybLayerExpertStore,
    step_state: TrellisMoEStepState,
    stage_group,
    ep_world: int,
    prev_store: Bvt4HybLayerExpertStore | None,
    prefetch_stream: torch.cuda.Stream | None,
    fp8_grad_a2a: bool = True,
    return_d_wts: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    del x_flat_orig, y_out_cached, prev_store, prefetch_stream, step_state
    T, H = d_y_out.shape
    (
        _, w_sorted, send_perm, tok_of_send_perm, send_splits, recv_splits, recv_perm, offs, _,
        cached_x_sorted_p,
    ) = routing_meta

    if cached_x_sorted_p is not None:
        x_sorted = mxfp8_unpack_dispatch(cached_x_sorted_p, H)
    else:
        x_recv_p = _a2a_dispatch(x_packed_cached[tok_of_send_perm], recv_splits, send_splits, stage_group, ep_world)
        x_sorted = mxfp8_unpack_dispatch(x_recv_p[recv_perm], H)
        del x_recv_p

    W13_hat = store.dequant_w13_bf16()
    pgu = _safe_grouped_mm_fwd(x_sorted, W13_hat, offs)
    del x_sorted

    dy_bf = d_y_out.to(torch.bfloat16)
    if fp8_grad_a2a:
        dy_p = mxfp8_pack_dispatch(dy_bf)
        dy_recv_p = _a2a_dispatch(dy_p[tok_of_send_perm], recv_splits, send_splits, stage_group, ep_world)
        del dy_p
        dy_sorted = mxfp8_unpack_dispatch(dy_recv_p[recv_perm], H)
        del dy_recv_p
    else:
        dy_recv = _a2a_dispatch(dy_bf[tok_of_send_perm], recv_splits, send_splits, stage_group, ep_world)
        dy_sorted = dy_recv[recv_perm].contiguous()
        del dy_recv
    dy_w = (dy_sorted.float() * w_sorted[:, None]).to(torch.bfloat16)
    del dy_sorted

    Wd_hat = store.dequant_w2_bf16()
    d_mid_q = _safe_grouped_mm_dx(dy_w, Wd_hat, offs)

    mid_q, d_pgu, dot_g, dot_u, d_w_sorted = fused_swiglu_bwd_and_scale_dot(
        pgu, d_mid_q, offs, store.n_local, w_sorted=w_sorted, return_d_wts=return_d_wts,
    )
    del pgu, d_mid_q

    dx_sorted_bf16 = _safe_grouped_mm_dx(d_pgu, W13_hat, offs)
    del d_pgu, W13_hat

    dWd = _safe_grouped_mm_dw(dy_w, mid_q, offs, store.n_local)
    del mid_q, dy_w
    dot_d0 = bf16_row_dot(dWd, Wd_hat, col_off=0, k_len=I_LOC)
    dot_d1 = bf16_row_dot(dWd, Wd_hat, col_off=I_LOC, k_len=I_LOC)
    del dWd, Wd_hat

    store.accum_scale_grads_from_dots_(dot_g, dot_u, dot_d0, dot_d1)
    del dot_g, dot_u, dot_d0, dot_d1

    if fp8_grad_a2a:
        dx_p = mxfp8_pack_dispatch(dx_sorted_bf16)
        del dx_sorted_bf16
        dx_recv_p = torch.empty_like(dx_p)
        dx_recv_p[recv_perm] = dx_p
        del dx_p
        dx_back_p = _a2a_dispatch(dx_recv_p, send_splits, recv_splits, stage_group, ep_world)
        del dx_recv_p
        dx_back = mxfp8_unpack_dispatch(dx_back_p, H)
        del dx_back_p
    else:
        dx_recv = torch.empty_like(dx_sorted_bf16)
        dx_recv[recv_perm] = dx_sorted_bf16
        del dx_sorted_bf16
        dx_back = _a2a_dispatch(dx_recv, send_splits, recv_splits, stage_group, ep_world)
        del dx_recv

    d_work = torch.zeros((T, H), dtype=torch.float32, device=d_y_out.device)
    d_work.index_add_(0, tok_of_send_perm, dx_back.float())
    del dx_back
    dX_out = fused_h128_k32_inv(d_work)
    del d_work

    if d_w_sorted is not None:
        dw_recv = torch.empty_like(d_w_sorted)
        dw_recv[recv_perm] = d_w_sorted
        dw_send = _a2a_dispatch(dw_recv, send_splits, recv_splits, stage_group, ep_world)
        d_wts = torch.empty_like(dw_send)
        d_wts[send_perm] = dw_send
        return dX_out, d_wts.reshape(T, -1)
    return dX_out
