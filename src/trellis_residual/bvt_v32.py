# SPDX-License-Identifier: Apache-2.0
"""BVT v3.2 — Zero-SMEM Blackwell-Native Korobov-Weyl Viterbi Trellis Codec
  + Coalesced 2-bit delta-UE8M0 per-32 `sfb` (+0.0625 bpw, 0 B SMEM, 0 base array)
  + Hybrid `R400_DUAL2` (RATE=8: 2x R200_S32 dual-plane, shift=2, 4.00+0.0625 bpw, 0 extra scale bits)

Pure `src/trellis_residual/` implementation (zero external codec imports).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

# =============================================================================
# 1. Exact Hardware Constants (Bit-Identical to bvt_v32_kernels.cu)
# =============================================================================

BVT32_KMIX: int = 0x9E3779B1
BVT32_KADD: int = 0x85EBCA6B
BVT32_SIGN_SCATTER: int = 0x04081020

E2M1_POS_MAGS: Tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_NIB_TO_F32 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

BVT32_PAL16_IDX: Tuple[int, ...] = (0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7)
BVT32_PAL16_F32 = np.array([E2M1_POS_MAGS[i] for i in BVT32_PAL16_IDX], dtype=np.float32)

K32_PERM = np.array([
    0, 1, 8, 9,    4, 5, 12, 13,   2, 3, 10, 11,   6, 7, 14, 15,
    20, 21, 28, 29, 16, 17, 24, 25, 22, 23, 30, 31, 18, 19, 26, 27,
], dtype=np.int64)

QMMA_LANE128_TO_H128 = np.array([
    ks * 32 + (int(K32_PERM[t * 4 + j]) if half == 0 else int(K32_PERM[16 + t * 4 + j]))
    for t in range(4)
    for ks in range(4)
    for half in range(2)
    for j in range(4)
], dtype=np.int64)

QMMA_H128_TO_LANE128 = np.argsort(QMMA_LANE128_TO_H128).astype(np.int64)

QMMA_LANE128_TO_K32 = np.array([
    ks * 32 + half * 16 + t * 4 + j
    for t in range(4)
    for ks in range(4)
    for half in range(2)
    for j in range(4)
], dtype=np.int64)

QMMA_K32_TO_LANE128 = np.argsort(QMMA_LANE128_TO_K32).astype(np.int64)

RATE_DUAL2: int = 8
SFB_DELTA_BPW: float = 0.0625  # 2 bits per 32 weights = 16 bytes per (N=16, K=128) SB


@dataclass(frozen=True)
class BVT32RateSpec:
    rate_id: int
    name: str
    B: int          # code bits per 8 weights (sb_bytes = 32 * B)
    code_bpw: float # code payload bpw (excl. +0.0625 bpw delta2)
    k_step: int     # bits per 4-weight step (0 for raw4, 8 for dual2 plane)
    L: int          # trellis window width in bits
    S_bits: int     # L - k_step
    g_nom: float    # nominal scale multiplier at delta2=1 (s0_init = rms * g_nom * 0.5)
    n01_mse: float  # verified N(0,1) NMSE
    is_dual2: bool = False

    @property
    def bpw(self) -> float:
        """Total bit-rate including coalesced 2-bit per-32 delta2 (+0.0625 bpw)."""
        return self.code_bpw + SFB_DELTA_BPW

    @property
    def S(self) -> int:
        return 1 << self.S_bits if self.k_step > 0 else 0

    @property
    def sb_bytes(self) -> int:
        return 32 * self.B


BVT32_RATE_SPECS: Dict[int, BVT32RateSpec] = {
    0: BVT32RateSpec(0, "BVT32_175",       14, 1.75,  7, 12, 5, 0.40, 0.10780, False),
    1: BVT32RateSpec(1, "BVT32_200",       16, 2.00,  8, 13, 5, 0.40, 0.07699, False),
    2: BVT32RateSpec(2, "BVT32_225",       18, 2.25,  9, 13, 4, 0.40, 0.05717, False),
    3: BVT32RateSpec(3, "BVT32_250",       20, 2.50, 10, 14, 4, 0.45, 0.04174, False),
    4: BVT32RateSpec(4, "BVT32_275",       22, 2.75, 11, 15, 4, 0.45, 0.03025, False),
    5: BVT32RateSpec(5, "BVT32_300",       24, 3.00, 12, 16, 4, 0.45, 0.02247, False),
    6: BVT32RateSpec(6, "BVT32_350",       28, 3.50, 14, 16, 2, 0.50, 0.01500, False),
    7: BVT32RateSpec(7, "BVT32_400_RAW",   32, 4.00,  0,  0, 0, 0.50, 0.01190, False),
    8: BVT32RateSpec(8, "BVT32_400_DUAL2", 32, 4.00,  8, 13, 5, 0.44, 0.00609, True),
}

RATE_ID_MAP: Dict[str, int] = {sp.name: sp.rate_id for sp in BVT32_RATE_SPECS.values()}
RATE_ID_TO_NAME: Dict[int, str] = {sp.rate_id: sp.name for sp in BVT32_RATE_SPECS.values()}
RATE_ID_TO_B: Tuple[int, ...] = tuple(BVT32_RATE_SPECS[r].B for r in range(len(BVT32_RATE_SPECS)))
RATE_ID_TO_CODE_BPW: Tuple[float, ...] = tuple(BVT32_RATE_SPECS[r].code_bpw for r in range(len(BVT32_RATE_SPECS)))
RATE_ID_TO_BPW: Tuple[float, ...] = tuple(BVT32_RATE_SPECS[r].bpw for r in range(len(BVT32_RATE_SPECS)))


def rate_sb_bytes(rate_id: int) -> int:
    """Exact code super-block byte size for `(N=16, K=128)` = `32 * B` bytes (64B-aligned, 0 pad)."""
    return RATE_ID_TO_B[int(rate_id)] * 32


def detect_cuda_arch() -> str:
    if not torch.cuda.is_available():
        return "sm_120a"
    major, minor = torch.cuda.get_device_capability()
    if major >= 10:
        return f"sm_{major}{minor}a"
    return f"sm_{major}{minor}"


# =============================================================================
# 2. Fast Orthogonal Transforms (Self-Contained FWHT128 & FWHT512)
# =============================================================================

def fwht128_torch(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal 128-point Walsh-Hadamard transform along the last dimension."""
    orig = x.shape
    D = orig[-1]
    assert D % 128 == 0, f"Expected last dim % 128 == 0, got {D}"
    y = x.float().reshape(-1, D // 128, 128).contiguous()
    for step in (1, 2, 4, 8, 16, 32, 64):
        y = y.reshape(-1, 128 // (2 * step), 2, step)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2)
    return (y.reshape(orig) * (1.0 / math.sqrt(128.0))).contiguous()


def fwht512_torch(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal 512-point Walsh-Hadamard transform along the last dimension."""
    orig = x.shape
    D = orig[-1]
    assert D % 512 == 0, f"Expected last dim % 512 == 0, got {D}"
    y = x.float().reshape(-1, D // 512, 512).contiguous()
    for step in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        y = y.reshape(-1, 512 // (2 * step), 2, step)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2)
    return (y.reshape(orig) * (1.0 / math.sqrt(512.0))).contiguous()


def fuse_w2_h512_left(W2: torch.Tensor) -> torch.Tensor:
    """Pre-fuse orthonormal H512 onto the output rows of W2: W2_rot = H512 @ W2."""
    assert W2.ndim == 2 and W2.shape[0] % 512 == 0, f"Expected [H, I] with H%512==0, got {tuple(W2.shape)}"
    return fwht512_torch(W2.t().contiguous()).t().contiguous()


def permute_h128_to_lane128(W_rot: torch.Tensor) -> torch.Tensor:
    orig = W_rot.shape
    assert orig[-1] % 128 == 0
    perm = torch.from_numpy(QMMA_LANE128_TO_H128).to(W_rot.device)
    return W_rot.reshape(*orig[:-1], orig[-1] // 128, 128)[..., perm].reshape(orig).contiguous()


def unpermute_lane128_to_h128(W_lane: torch.Tensor) -> torch.Tensor:
    orig = W_lane.shape
    perm = torch.from_numpy(QMMA_H128_TO_LANE128).to(W_lane.device)
    return W_lane.reshape(*orig[:-1], orig[-1] // 128, 128)[..., perm].reshape(orig).contiguous()


def unpermute_lane128_to_k32(W_lane: torch.Tensor) -> torch.Tensor:
    orig = W_lane.shape
    perm = torch.from_numpy(QMMA_K32_TO_LANE128).to(W_lane.device)
    return W_lane.reshape(*orig[:-1], orig[-1] // 128, 128)[..., perm].reshape(orig).contiguous()


def verify_exact_e2m1_bvt32(Q_e2m1: torch.Tensor) -> Dict[str, Any]:
    ref = torch.tensor(
        [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        device=Q_e2m1.device, dtype=torch.float32,
    )
    qf = Q_e2m1.detach().float().reshape(-1)
    min_d = (qf[:, None] - ref[None, :]).abs().amin(dim=1)
    n_bad = int((min_d > 0.0).sum().item())
    return {"e2m1_exact_ok": n_bad == 0, "n_bad": n_bad, "max_err": float(min_d.max().item())}


# =============================================================================
# 3. Bit-Exact CPU Reference Hash, Bitstream Packer & Unpacker
# =============================================================================

def bvt32_hash4_np(windows_u32: np.ndarray) -> np.ndarray:
    s = np.asarray(windows_u32, dtype=np.uint64)
    h = ((s * np.uint64(BVT32_KMIX) + np.uint64(BVT32_KADD)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    out = np.empty((*s.shape, 4), dtype=np.float32)
    for j in range(4):
        m = (h >> np.uint32(16 + 4 * j)) & np.uint32(15)
        sg = (h >> np.uint32(12 + j)) & np.uint32(1)
        mag = BVT32_PAL16_F32[m]
        out[..., j] = np.where(sg != 0, -mag, mag)
    return out


def pack_u_steps_to_tile_words_np(u_steps: np.ndarray, rate_id: int) -> np.ndarray:
    """Pack `[..., 8]` step symbols -> `[..., 4]` uint32 words (or for RATE=8 dual2: `[..., 2, 8]` -> `[..., 2, 4]`)."""
    sp = BVT32_RATE_SPECS[int(rate_id)]
    if sp.is_dual2:
        u = np.asarray(u_steps, dtype=np.uint64)
        assert u.shape[-2:] == (2, 8), f"RATE=8 dual2 expects [..., 2, 8], got {u.shape}"
        w_hi = pack_u_steps_to_tile_words_np(u[..., 0, :], 1)
        w_lo = pack_u_steps_to_tile_words_np(u[..., 1, :], 1)
        return np.stack([w_hi, w_lo], axis=-2)

    u = np.asarray(u_steps, dtype=np.uint64)
    lead = u.shape[:-1]
    assert u.shape[-1] == 8
    words = np.zeros((*lead, 4), dtype=np.uint32)
    if sp.k_step == 0:
        for ks in range(4):
            words[..., ks] = ((u[..., 2 * ks] & 0xFFFF) | ((u[..., 2 * ks + 1] & 0xFFFF) << 16)).astype(np.uint32)
        return words

    ks_bits = sp.k_step
    for t in range(8):
        val = u[..., t] & np.uint64((1 << ks_bits) - 1)
        bit_pos = t * ks_bits
        w_idx = bit_pos >> 5
        rem = bit_pos & 31
        words[..., w_idx] |= ((val << np.uint64(rem)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        if rem + ks_bits > 32:
            words[..., w_idx + 1] |= (val >> np.uint64(32 - rem)).astype(np.uint32)
    return words


def pack_sfb_delta_bytes_np(d2_packed_nk: np.ndarray | torch.Tensor) -> np.ndarray:
    """Pack `[N, K//128]` uint8 packed delta2 bytes -> coalesced `[N//16, K//128, 16]` uint8 flat bytes."""
    if isinstance(d2_packed_nk, torch.Tensor):
        arr = d2_packed_nk.detach().cpu().numpy().astype(np.uint8, copy=False)
    else:
        arr = np.asarray(d2_packed_nk, dtype=np.uint8)
    assert arr.ndim == 2 and arr.shape[0] % 16 == 0, f"Expected [N, K//128] with N%16==0, got {arr.shape}"
    N, n_k128 = arr.shape
    out = np.ascontiguousarray(arr.reshape(N // 16, 16, n_k128).transpose(0, 2, 1))
    return out.reshape(-1)


# =============================================================================
# 4. GPU Viterbi Engine & Exact Block-32 LDLQ + Per-32 delta2 + R400_DUAL2 Encoder
# =============================================================================

_GPU_BVT32_CACHE: Dict[Tuple[int, str], Dict[str, Any]] = {}
_CUDA_ENC_LIB: Any = None
_CUDA_ENC_TRIED: bool = False


def _try_get_cuda_enc_lib() -> Any:
    global _CUDA_ENC_LIB, _CUDA_ENC_TRIED
    if not _CUDA_ENC_TRIED:
        _CUDA_ENC_TRIED = True
        try:
            from .bvt_v32_cuda import load_bvt32_lib
            _CUDA_ENC_LIB = load_bvt32_lib()
        except Exception:
            _CUDA_ENC_LIB = None
    return _CUDA_ENC_LIB


@torch.no_grad()
def _get_gpu_bvt32_tables(rate_id: int, dev: torch.device) -> Dict[str, Any]:
    eff_r = 1 if int(rate_id) == RATE_DUAL2 else int(rate_id)
    key = (eff_r, str(dev))
    if key in _GPU_BVT32_CACHE:
        return _GPU_BVT32_CACHE[key]
    sp = BVT32_RATE_SPECS[eff_r]
    if sp.k_step == 0:
        lv = torch.tensor(
            [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
            device=dev, dtype=torch.float32,
        )
        nibs = torch.tensor(
            [15, 14, 13, 12, 11, 10, 9, 0, 1, 2, 3, 4, 5, 6, 7],
            device=dev, dtype=torch.int64,
        )
        out = {"spec": sp, "raw_levels": lv, "raw_nibs": nibs}
        _GPU_BVT32_CACHE[key] = out
        return out

    N = 1 << sp.L
    S = sp.S
    B_step = 1 << sp.k_step
    K_par = B_step // S
    s = torch.arange(N, device=dev, dtype=torch.int64)
    h = (s * BVT32_KMIX + BVT32_KADD) & 0xFFFFFFFF
    pal = torch.tensor(BVT32_PAL16_F32, device=dev, dtype=torch.float32)
    cols = []
    for j in range(4):
        m = (h >> (16 + 4 * j)) & 15
        sg = (h >> (12 + j)) & 1
        cols.append(pal[m] * torch.where(sg != 0, -1.0, 1.0))
    tbl = torch.stack(cols, dim=-1).contiguous()
    sc_ar = torch.arange(S, device=dev, dtype=torch.long)[:, None, None]
    pa_ar = torch.arange(K_par, device=dev, dtype=torch.long)[None, :, None]
    sn_ar = torch.arange(S, device=dev, dtype=torch.long)[None, None, :]
    w_idx = (sn_ar << sp.k_step) | (pa_ar << sp.S_bits) | sc_ar
    v_sps = tbl[w_idx]
    out = {
        "spec": sp,
        "tbl": tbl,
        "V_mat": v_sps.reshape(N, 4).t().contiguous(),
        "V2_mat": (v_sps * v_sps).reshape(N, 4).t().contiguous(),
        "S": S,
        "K_par": K_par,
    }
    _GPU_BVT32_CACHE[key] = out
    return out


def _d2_packed_to_mult32(d2_packed: Optional[torch.Tensor], N_rows: int, dev: torch.device) -> torch.Tensor:
    """Expand `[N_rows]` uint8 packed delta2 -> `[N_rows, 32]` float32 multipliers {1,2,4,8}."""
    if d2_packed is None:
        return torch.ones((N_rows, 32), device=dev, dtype=torch.float32)
    d2 = d2_packed.to(device=dev, dtype=torch.int64)
    d_ks = torch.stack([(d2 >> (2 * ks)) & 3 for ks in range(4)], dim=1)  # [N_rows, 4]
    return torch.exp2(d_ks.float()).repeat_interleave(8, dim=1)


@torch.no_grad()
def quant_blk32_viterbi_exact_v32(
    target: torch.Tensor,
    h_diag: torch.Tensor,
    rate_id: int,
    *,
    d2_packed: Optional[torch.Tensor] = None,
    return_u_steps: bool = True,
    row_chunk: int = 256,
    use_cuda_kernel: bool = True,
    use_wava: bool = False,
    wava_revs: int = 2,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Exact diagonal-Hessian-weighted circular Viterbi quantization of `target [N, 32]` with per-ks `delta2`.

    `target` is pre-divided by continuous row scale `s0` (NOT yet divided by `2^delta2`).
    Returns:
      - `q_out [N, 32]` float32 unscaled lattice coordinates (`q_e2m1` for rates 0..7; `q_hi + 0.25*q_lo` for rate 8!)
      - `u_steps`: `[N, 8]` int64 for rates 0..7, or `[N, 2, 8]` int64 (`[hi, lo]`) for rate 8!
    """
    N_rows = target.shape[0]
    dev = target.device
    rid = int(rate_id)

    # Normalize diagonal Hessian weights into [0, 1] so Viterbi costs never overflow FP32 or collide with DP sentinels.
    hd_safe = h_diag.detach().float().clamp(min=0.0)
    hd_max = hd_safe.amax()
    if torch.isfinite(hd_max) and float(hd_max.item()) > 0.0:
        hd_safe = hd_safe / hd_max
    else:
        hd_safe = torch.ones_like(hd_safe)

    if rid == RATE_DUAL2:
        mult = _d2_packed_to_mult32(d2_packed, N_rows, dev)
        q_hi, u_hi = quant_blk32_viterbi_exact_v32(
            target, hd_safe, 1, d2_packed=d2_packed, return_u_steps=return_u_steps,
            row_chunk=row_chunk, use_cuda_kernel=use_cuda_kernel,
            use_wava=use_wava, wava_revs=wava_revs,
        )
        # Residual in target-space scaled by 4.0 so k_bvt32_viterbi_encode_blk32 divides by 2^d2 -> exact 4*(target/2^d2 - q_hi)!
        res_tgt = 4.0 * (target - q_hi * mult)
        q_lo, u_lo = quant_blk32_viterbi_exact_v32(
            res_tgt, hd_safe, 1, d2_packed=d2_packed, return_u_steps=return_u_steps,
            row_chunk=row_chunk, use_cuda_kernel=use_cuda_kernel,
            use_wava=use_wava, wava_revs=wava_revs,
        )
        q_tot = q_hi + 0.25 * q_lo
        u_tot = torch.stack([u_hi, u_lo], dim=1) if (return_u_steps and u_hi is not None and u_lo is not None) else None
        return q_tot, u_tot

    if use_cuda_kernel and target.is_cuda and 0 <= rid < 7:
        lib = _try_get_cuda_enc_lib()
        if lib is not None:
            tgt_c = target.contiguous().float()
            hd_c = hd_safe.contiguous().float()
            d2_c = None if d2_packed is None else d2_packed.contiguous().to(torch.uint8)
            q_out = torch.empty((N_rows, 32), device=dev, dtype=torch.float32)
            u_out = torch.empty((N_rows, 8), device=dev, dtype=torch.int64) if return_u_steps else None
            stream = torch.cuda.current_stream(dev).cuda_stream
            if use_wava and hasattr(lib, "bvt_v32_encode_blk32_wava_device"):
                rc = lib.bvt_v32_encode_blk32_wava_device(
                    tgt_c.data_ptr(),
                    hd_c.data_ptr(),
                    0 if d2_c is None else d2_c.data_ptr(),
                    rid,
                    q_out.data_ptr(),
                    0 if u_out is None else u_out.data_ptr(),
                    int(N_rows),
                    int(wava_revs),
                    stream,
                )
            else:
                rc = lib.bvt_v32_encode_blk32_device(
                    tgt_c.data_ptr(),
                    hd_c.data_ptr(),
                    0 if d2_c is None else d2_c.data_ptr(),
                    rid,
                    q_out.data_ptr(),
                    0 if u_out is None else u_out.data_ptr(),
                    int(N_rows),
                    stream,
                )
            if rc != 0:
                raise RuntimeError(f"bvt_v32_encode_blk32_device failed rc={rc} rate={rid}")
            return q_out, u_out

    rt = _get_gpu_bvt32_tables(rid, dev)
    sp: BVT32RateSpec = rt["spec"]
    mult = _d2_packed_to_mult32(d2_packed, N_rows, dev)
    tgt_s = target / mult

    if sp.k_step == 0:
        lv = rt["raw_levels"]
        nibs = rt["raw_nibs"]
        idx = (tgt_s[:, :, None] - lv[None, None, :]).abs().argmin(dim=2)
        q_out = lv[idx]
        if not return_u_steps:
            return q_out, None
        nb = nibs[idx].reshape(N_rows, 8, 4)
        u_steps = nb[:, :, 0] | (nb[:, :, 1] << 4) | (nb[:, :, 2] << 8) | (nb[:, :, 3] << 12)
        return q_out, u_steps

    S = rt["S"]
    K_par = rt["K_par"]
    tbl = rt["tbl"]
    V_mat = rt["V_mat"]
    V2_mat = rt["V2_mat"]
    hd_row = (hd_safe.unsqueeze(0) * (mult * mult)).reshape(N_rows, 8, 4)
    ar_s = torch.arange(S, device=dev)

    q_out = torch.empty((N_rows, 8, 4), device=dev, dtype=torch.float32)
    u_out = torch.empty((N_rows, 8), device=dev, dtype=torch.int64) if return_u_steps else None
    eff_chunk = min(row_chunk, max(32, (8 * 1024 * 1024) // max(1, 1 << sp.L)))
    xc_full = tgt_s.reshape(N_rows, 8, 4)

    for r0 in range(0, N_rows, eff_chunk):
        xc = xc_full[r0 : r0 + eff_chunk]
        hd = hd_row[r0 : r0 + eff_chunk]
        C = xc.shape[0]
        ar_c = torch.arange(C, device=dev)
        dp = torch.full((C, S, S), 1e30, device=dev, dtype=torch.float32)
        dp[:, ar_s, ar_s] = 0.0
        best_par = torch.empty((8, C, S, S), device=dev, dtype=torch.int16)
        best_prev = torch.empty((8, C, S, S), device=dev, dtype=torch.int16)

        for t in range(8):
            edge = (hd[:, t, :] @ V2_mat - 2.0 * ((xc[:, t, :] * hd[:, t, :]) @ V_mat)).reshape(C, S, K_par, S)
            edge_ss, arg_par = edge.min(dim=2)
            best_par[t] = arg_par.to(torch.int16)
            tot = dp[:, :, :, None] + edge_ss[:, None, :, :]
            dp, arg_prev = tot.min(dim=2)
            best_prev[t] = arg_prev.to(torch.int16)

        best_s0 = dp[:, ar_s, ar_s].argmin(dim=1)
        s_next_cur = best_s0.clone()
        for t in range(7, -1, -1):
            s_cur = best_prev[t, ar_c, best_s0, s_next_cur].long()
            par = best_par[t, ar_c, s_cur, s_next_cur].long()
            u_t = (par << sp.S_bits) | s_cur
            w_t = (s_next_cur << sp.k_step) | u_t
            q_out[r0 : r0 + C, t, :] = tbl[w_t]
            if u_out is not None:
                u_out[r0 : r0 + C, t] = u_t
            s_next_cur = s_cur

    return q_out.reshape(N_rows, 32), u_out


@torch.no_grad()
def _select_delta2_k128_exact(
    T_128: torch.Tensor,     # [N, 128] in lane128 order (pre-divided by row_scale)
    h_diag_128: torch.Tensor,# [128] in lane128 order
    rate_id: int,
    *,
    use_cuda_kernel: bool = True,
) -> torch.Tensor:
    """Choose globally optimal per-(row, ks) `delta2` in {0,1,2,3} for a K128 block under exact Viterbi+Hessian!

    Returns `[N]` uint8 packed `d0 | (d1<<2) | (d2<<4) | (d3<<6)`.
    """
    N = T_128.shape[0]
    dev = T_128.device
    # T_128 is [N, 4_t, 4_ks, 8]; h_diag_128 is [4_t, 4_ks, 8]
    T_t = T_128.reshape(N, 4, 32)
    hd_t = h_diag_128.reshape(4, 32)
    hd_ks = h_diag_128.reshape(4, 4, 8)
    T_ks = T_128.reshape(N, 4, 4, 8)

    err_ks = torch.empty((4, N, 4), device=dev, dtype=torch.float32)
    for d in range(4):
        d_byte = (d) | (d << 2) | (d << 4) | (d << 6)
        d2_const = torch.full((N,), d_byte, device=dev, dtype=torch.uint8)
        mult = float(1 << d)
        acc_err = torch.zeros((N, 4), device=dev, dtype=torch.float32)
        for t in range(4):
            q_dt, _ = quant_blk32_viterbi_exact_v32(
                T_t[:, t, :], hd_t[t], rate_id,
                d2_packed=d2_const, return_u_steps=False, use_cuda_kernel=use_cuda_kernel,
            )
            diff = T_ks[:, t, :, :] - q_dt.reshape(N, 4, 8) * mult
            acc_err += (diff * diff * hd_ks[t][None, :, :]).sum(dim=2)
        err_ks[d] = acc_err

    best_d = err_ks.argmin(dim=0).to(torch.uint8)  # [N, 4]
    return (best_d[:, 0] | (best_d[:, 1] << 2) | (best_d[:, 2] << 4) | (best_d[:, 3] << 6)).contiguous()


@torch.no_grad()
def prepare_bvt32_hpack_chol(
    H_in: Optional[torch.Tensor],
    K: int,
    device: torch.device,
    *,
    hpack: Optional[Dict[str, Any]] = None,
    damp: float = 0.03,
    apply_h128: bool = True,
    qmma_col_order: bool = True,
    need_k128_inv: bool = False,
) -> Dict[str, Any]:
    """Precompute damped rotated Hessian, Cholesky factor, and batched 32x32 (optional 128x128) inverses.

    Reusable across all TP ranks sharing `H_in` (replaces 192+48 sequential Python triangular
    solves with 1 batched CUDA solve and avoids 4x redundant Cholesky factorizations).
    """
    if hpack is not None:
        ci = hpack["col_idx"]
        if not torch.equal(ci, torch.arange(K, device=ci.device, dtype=ci.dtype)):
            raise ValueError("BVT v3.2 strictly requires actorder=False, block8_actorder=False!")
        H_rot = hpack["H_d"].to(device=device, dtype=torch.float32)
    elif H_in is not None:
        H0 = 0.5 * (H_in.to(device=device, dtype=torch.float32) + H_in.to(device=device, dtype=torch.float32).t())
        H_rot = fwht128_torch(fwht128_torch(H0).t()).t() if apply_h128 else H0
        diag_mean = torch.diagonal(H_rot).mean().clamp(min=1e-6)
        if damp > 0.0:
            H_rot = H_rot + (damp * diag_mean) * torch.eye(K, device=device, dtype=torch.float32)
    else:
        H_rot = torch.eye(K, device=device, dtype=torch.float32)

    if qmma_col_order:
        perm_full = (
            torch.arange(K // 128, device=device)[:, None] * 128
            + torch.from_numpy(QMMA_LANE128_TO_H128).to(device)[None, :]
        ).reshape(-1)
        H_enc = H_rot.index_select(0, perm_full).index_select(1, perm_full)
    else:
        H_enc = H_rot

    L_chol = torch.linalg.cholesky(H_enc)
    L_diag = torch.diagonal(L_chol).clamp(min=1e-6)
    h_diag = L_diag * L_diag
    n_blk32 = K // 32
    eye32 = torch.eye(32, device=device, dtype=torch.float32).expand(n_blk32, 32, 32)
    L_blks = L_chol.view(n_blk32, 32, n_blk32, 32).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
    L_blk_inv = torch.linalg.solve_triangular(L_blks, eye32, upper=False)

    L_k128_inv: Optional[torch.Tensor] = None
    if need_k128_inv:
        n_k128 = K // 128
        eye128 = torch.eye(128, device=device, dtype=torch.float32).expand(n_k128, 128, 128)
        L_k128_blks = L_chol.view(n_k128, 128, n_k128, 128).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
        L_k128_inv = torch.linalg.solve_triangular(L_k128_blks, eye128, upper=False)

    return {
        "H_enc": H_enc,
        "L_chol": L_chol,
        "h_diag": h_diag,
        "L_blk_inv": L_blk_inv,
        "L_k128_inv": L_k128_inv,
    }


@torch.no_grad()
def encode_bvt32_matrix(
    W: torch.Tensor,
    rate_id: int,
    *,
    H_in: Optional[torch.Tensor] = None,
    hpack: Optional[Dict[str, Any]] = None,
    hpack_chol: Optional[Dict[str, Any]] = None,
    damp: float = 0.03,
    scale_iters: int = 2,
    apply_h128: bool = True,
    fuse_w2_h512: bool = False,
    qmma_col_order: bool = True,
    verify_e2m1: bool = True,
    enable_delta2: bool = True,
    final_h_scale: bool = True,
    use_wava: bool = False,
    wava_revs: int = 2,
) -> Dict[str, Any]:
    """Encode weight matrix `W [N, K]` into bit-exact `BVT v3.2` super-blocks + `sfb_delta`.

    Supports all 9 rates (`0..7` single-plane + `8 = BVT32_400_DUAL2`), with exact
    Block-32 LDLQ error feedback using the actual `2^delta2`-scaled quantized weights
    and closed-form Hessian-optimal continuous FP16 `row_scale` refinement (including
    after the final iteration when `final_h_scale=True`, enabling fast `scale_iters=1`).
    Pass `hpack_chol` from `prepare_bvt32_hpack_chol()` to share Cholesky across TP ranks.
    """
    dev = W.device
    Wf = W.to(dtype=torch.float32)
    N, K = Wf.shape
    assert N % 16 == 0 and K % 128 == 0, f"Expected N%16==0, K%128==0, got {(N, K)}"

    W_work = fuse_w2_h512_left(Wf) if fuse_w2_h512 else Wf
    W_rot = fwht128_torch(W_work) if apply_h128 else W_work.clone()
    W_enc = permute_h128_to_lane128(W_rot) if qmma_col_order else W_rot

    if hpack_chol is None or (enable_delta2 and hpack_chol.get("L_k128_inv") is None):
        hpack_chol = prepare_bvt32_hpack_chol(
            H_in, K, dev, hpack=hpack, damp=damp,
            apply_h128=apply_h128, qmma_col_order=qmma_col_order,
            need_k128_inv=enable_delta2,
        )
    H_enc = hpack_chol["H_enc"]
    L_chol = hpack_chol["L_chol"]
    h_diag = hpack_chol["h_diag"]
    L_blk_inv = hpack_chol["L_blk_inv"]
    L_k128_inv = hpack_chol["L_k128_inv"]

    n_blk32 = K // 32
    n_k128 = K // 128

    rid = int(rate_id)
    sp = BVT32_RATE_SPECS[rid]
    h_w = h_diag / h_diag.mean().clamp(min=1e-12)
    rms = (W_enc.pow(2) * h_w[None, :]).mean(dim=1).sqrt().clamp(min=1e-8)
    # Center initial s0 at 0.5 * rms * g_nom so delta2=1 matches v3.1 baseline exactly,
    # delta2=0 gives 0.5x finer resolution for quiet k32 blocks, and delta2=2,3 give 2x,4x for spikes!
    init_mult = 0.5 if enable_delta2 else 1.0
    row_scale = (rms * sp.g_nom * init_mult).to(torch.float16).float().clamp(min=1e-6)
    min_safe_s0: Optional[torch.Tensor] = None
    if enable_delta2:
        # Ensure extreme outlier rows never overflow delta2=3 (max level 6.0 * 8 = 48.0 * s0)
        row_max = W_enc.abs().amax(dim=1)
        min_safe_s0 = (row_max / 46.0).to(torch.float16).float()
        row_scale = torch.maximum(row_scale, min_safe_s0).clamp(min=1e-6)

    Q_eff_best = torch.empty_like(W_enc)
    Q_raw_best = torch.empty_like(W_enc)
    d2_best = torch.zeros((N, n_k128), device=dev, dtype=torch.uint8)
    if sp.is_dual2:
        u_steps_best = torch.empty((N, n_blk32, 2, 8), device=dev, dtype=torch.int64)
    else:
        u_steps_best = torch.empty((N, n_blk32, 8), device=dev, dtype=torch.int64)

    for it in range(max(1, scale_iters)):
        acc_res = torch.zeros((N, K), device=dev, dtype=torch.float32)
        last_it = (it == scale_iters - 1)
        for kb in range(n_k128 - 1, -1, -1):
            c128_0, c128_1 = 128 * kb, 128 * kb + 128
            if enable_delta2:
                assert L_k128_inv is not None
                T_128 = (W_enc[:, c128_0:c128_1] + acc_res[:, c128_0:c128_1] @ L_k128_inv[kb]) / row_scale[:, None]
                d2_kb = _select_delta2_k128_exact(T_128, h_diag[c128_0:c128_1], rid)
            else:
                d2_kb = torch.zeros((N,), device=dev, dtype=torch.uint8)
            d2_best[:, kb] = d2_kb
            mult_32 = _d2_packed_to_mult32(d2_kb, N, dev)

            for t in (3, 2, 1, 0):
                b = 4 * kb + t
                c0, c1 = 32 * b, 32 * b + 32
                target = (W_enc[:, c0:c1] + acc_res[:, c0:c1] @ L_blk_inv[b]) / row_scale[:, None]
                q_b, u_b = quant_blk32_viterbi_exact_v32(
                    target, h_diag[c0:c1], rid, d2_packed=d2_kb, return_u_steps=last_it,
                    use_wava=use_wava, wava_revs=wava_revs,
                )
                q_eff_b = q_b * mult_32
                Q_raw_best[:, c0:c1] = q_b
                Q_eff_best[:, c0:c1] = q_eff_b
                if last_it and u_b is not None:
                    u_steps_best[:, b] = u_b
                err_b = W_enc[:, c0:c1] - q_eff_b * row_scale[:, None]
                if b > 0:
                    acc_res[:, :c0].addmm_(err_b, L_chol[c0:c1, :c0])

        if (not last_it) or final_h_scale:
            QH = Q_eff_best @ H_enc
            num = (W_enc * QH).sum(dim=1)
            den = (Q_eff_best * QH).sum(dim=1).clamp(min=1e-12)
            s_opt = (num / den).clamp(min=1e-6)
            s_opt = torch.where(den < 1e-10, row_scale, s_opt)
            row_scale = s_opt.to(torch.float16).float().clamp(min=1e-6)
            if min_safe_s0 is not None:
                row_scale = torch.maximum(row_scale, min_safe_s0).clamp(min=1e-6)

    if verify_e2m1 and not sp.is_dual2:
        chk = verify_exact_e2m1_bvt32(Q_raw_best)
        assert chk["e2m1_exact_ok"], f"Non-E2M1 value detected: {chk}"

    row_scale_fp16 = row_scale.to(torch.float16).contiguous()
    W_hat_enc = Q_eff_best * row_scale_fp16.float()[:, None]
    W_hat_rot = unpermute_lane128_to_h128(W_hat_enc) if qmma_col_order else W_hat_enc
    W_hat_work = fwht128_torch(W_hat_rot) if apply_h128 else W_hat_rot
    W_hat = fuse_w2_h512_left(W_hat_work) if fuse_w2_h512 else W_hat_work
    W_k32_ref = unpermute_lane128_to_k32(W_hat_enc) if qmma_col_order else W_hat_enc

    tile_words_u32 = pack_u_steps_to_tile_words_np(u_steps_best.cpu().numpy(), rid)
    sfb_delta_bytes = pack_sfb_delta_bytes_np(d2_best)

    # Telemetry on delta2 distribution & saturation
    d_unpacked = torch.stack([(d2_best.long() >> (2 * ks)) & 3 for ks in range(4)], dim=-1)  # [N, n_k128, 4]
    d2_hist = [float((d_unpacked == d).float().mean().item()) for d in range(4)]
    w_ks_max = W_enc.reshape(N, n_k128, 4, 4, 8).abs().amax(dim=(2, 4))  # [N, n_k128, 4]
    max_cap = (7.5 if sp.is_dual2 else 6.0) * 8.0 * row_scale_fp16.float()[:, None, None]
    clip_frac = float((w_ks_max > max_cap).float().mean().item())

    return {
        "rate_id": rid,
        "B": sp.B,
        "tile_words_u32": tile_words_u32,
        "sfb_delta_bytes": sfb_delta_bytes,         # flat uint8 [N//16 * K//128 * 16]
        "d2_packed_nk": d2_best.cpu(),              # [N, K//128] uint8
        "row_scale_fp16": row_scale_fp16,           # [N] fp16
        "Q_eff": Q_eff_best,                        # [N, K] Q * 2^delta2 in W_enc order
        "W_hat": W_hat,                             # [N, K] float32 in original space
        "W_k32_ref": W_k32_ref,                     # [N, K] float32 in K32_PERM order
        "fuse_w2_h512": bool(fuse_w2_h512),
        "d2_hist": d2_hist,
        "d2_clip_frac": clip_frac,
        "overflows": 0,
    }


def compute_bvt32_byte_ledger(
    E: int,
    H: int,
    I: int,
    w1_rates: Sequence[int],
    w2_rates: Sequence[int],
    *,
    gated_w1: bool = True,
) -> Dict[str, Any]:
    """Exact resident GPU byte ledger for BVT v3.2 (codes + 2-bit per-32 sfb_delta + FP16 s0 + meta)."""
    FC1 = 2 * I if gated_w1 else I
    assert len(w1_rates) == E and len(w2_rates) == E
    assert FC1 % 16 == 0 and H % 128 == 0 and I % 128 == 0

    w1_sb_cnt = (FC1 // 16) * (H // 128)
    w2_sb_cnt = (H // 16) * (I // 128)
    w1_payload = sum(w1_sb_cnt * rate_sb_bytes(int(r)) for r in w1_rates)
    w2_payload = sum(w2_sb_cnt * rate_sb_bytes(int(r)) for r in w2_rates)
    payload_bytes = w1_payload + w2_payload
    sfb_delta_bytes = E * (w1_sb_cnt + w2_sb_cnt) * 16
    row_scale_bytes = E * (FC1 + H) * 2
    offsets_bytes = E * 8 * 2
    rates_bytes = E * 1 * 2
    total_bytes = payload_bytes + sfb_delta_bytes + row_scale_bytes + offsets_bytes + rates_bytes
    total_weights = E * (FC1 * H + H * I)
    return {
        "scale_mode": "s0_delta2",
        "num_experts": int(E),
        "hidden": int(H),
        "inter": int(I),
        "gated_w1": bool(gated_w1),
        "total_weights": int(total_weights),
        "payload_bytes": int(payload_bytes),
        "sfb_delta_bytes": int(sfb_delta_bytes),
        "align_pad_bytes": 0,
        "row_scale_bytes": int(row_scale_bytes),
        "offsets_bytes": int(offsets_bytes),
        "rates_bytes": int(rates_bytes),
        "total_resident_bytes": int(total_bytes),
        "code_bpw": round(8.0 * payload_bytes / total_weights, 6),
        "sfb_delta_bpw": round(8.0 * sfb_delta_bytes / total_weights, 6),
        "effective_bpw": round(8.0 * total_bytes / total_weights, 6),
    }


__all__ = [
    "BVT32_KADD",
    "BVT32_KMIX",
    "BVT32_PAL16_F32",
    "BVT32_PAL16_IDX",
    "BVT32_RATE_SPECS",
    "BVT32_SIGN_SCATTER",
    "BVT32RateSpec",
    "E2M1_NIB_TO_F32",
    "E2M1_POS_MAGS",
    "K32_PERM",
    "QMMA_H128_TO_LANE128",
    "QMMA_K32_TO_LANE128",
    "QMMA_LANE128_TO_H128",
    "QMMA_LANE128_TO_K32",
    "RATE_DUAL2",
    "RATE_ID_MAP",
    "RATE_ID_TO_B",
    "RATE_ID_TO_BPW",
    "RATE_ID_TO_CODE_BPW",
    "RATE_ID_TO_NAME",
    "SFB_DELTA_BPW",
    "bvt32_hash4_np",
    "compute_bvt32_byte_ledger",
    "detect_cuda_arch",
    "encode_bvt32_matrix",
    "fuse_w2_h512_left",
    "fwht128_torch",
    "fwht512_torch",
    "pack_sfb_delta_bytes_np",
    "pack_u_steps_to_tile_words_np",
    "permute_h128_to_lane128",
    "prepare_bvt32_hpack_chol",
    "quant_blk32_viterbi_exact_v32",
    "rate_sb_bytes",
    "unpermute_lane128_to_h128",
    "unpermute_lane128_to_k32",
    "verify_exact_e2m1_bvt32",
]
