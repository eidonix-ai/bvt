# SPDX-License-Identifier: Apache-2.0
"""Blackwell CUDA JIT Wrapper for BVT v3.3 PAIR8K O(S) WAVA Encoder & Unpacker.

Original PAIR8K codec and O(S) circular WAVA algorithm by Martin Vit (@voipmonitor).
Compiles `cuda/bvt_v33_pair8k_kernels.cu` for `sm_120a` (RTX PRO 6000 / GB202) or
`sm_121a` (DGX Spark / GB10) with `--ptxas-options=-v,-warn-spills` (`0 B` stack,
`0` spills, `0 B` gmem/.bss across all 10 kernels).
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .bvt_v32 import detect_cuda_arch
from .bvt_v33_pair8k import (
    PAIR8K_F32,
    PAIR8K_FULL_MENU,
    PAIR8K_MENU,
    PAIR8K_RATE_SPECS,
    PAIR8K_U16,
    _normalize_h_diag,
    pair8k_sb_bytes,
)

_LOADED_LIBS: Dict[str, ctypes.CDLL] = {}
_PAIR_H2_CACHE: Dict[str, torch.Tensor] = {}


def _configure_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp, ci, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    lib.bvt_v33_pair8k_encode_blk32_device.argtypes = [
        ci, vp, vp, vp, vp, cf, vp, vp, ci, ci, ci, ci, vp,
    ]
    lib.bvt_v33_pair8k_encode_blk32_device.restype = ci
    lib.bvt_v33_pair8k_unpack_device.argtypes = [vp, ci, vp, vp, vp, ci, ci, vp]
    lib.bvt_v33_pair8k_unpack_device.restype = ci
    lib.bvt_v33_pair8k_decode_host.argtypes = [vp, ci, vp, vp, vp, ci, ci]
    lib.bvt_v33_pair8k_decode_host.restype = ci
    return lib


def _find_nvcc() -> str:
    cuda_home = os.environ.get("CUDA_HOME", "")
    if cuda_home and os.path.isfile(os.path.join(cuda_home, "bin", "nvcc")):
        return os.path.join(cuda_home, "bin", "nvcc")
    for sp in sys.path:
        cand = os.path.join(sp, "nvidia", "cu13", "bin", "nvcc")
        if os.path.isfile(cand):
            return cand
    found = shutil.which("nvcc")
    if found:
        return found
    for sys_cand in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-13.2/bin/nvcc", "/usr/local/cuda-13.0/bin/nvcc"):
        if os.path.isfile(sys_cand):
            return sys_cand
    return "nvcc"


def _find_cccl_includes() -> List[str]:
    incs: List[str] = []
    for sp in sys.path:
        for rel in ("nvidia/cu13/include/cccl", "flashinfer/data/cccl/libcudacxx/include"):
            p = Path(sp) / rel
            if p.is_dir() and str(p) not in incs:
                incs.append(str(p))
    for p in (
        Path("/usr/local/cuda/include/cccl"),
        Path("/usr/local/cuda-13.2/include/cccl"),
        Path("/usr/local/cuda-13.0/include/cccl"),
        Path("/usr/local/cuda/targets/x86_64-linux/include/cccl"),
        Path("/usr/local/cuda/targets/sbsa-linux/include/cccl"),
    ):
        if p.is_dir() and str(p) not in incs:
            incs.append(str(p))
    return incs


def _find_host_cxx() -> Optional[str]:
    """Return an explicit C++ compiler for `-ccbin` if available (avoids gcc/g++ mismatch)."""
    env_cxx = os.environ.get("BVT_NVCC_CCBIN") or os.environ.get("CXX")
    if env_cxx and shutil.which(env_cxx):
        return shutil.which(env_cxx)
    for cand in ("g++", "g++-13", "g++-12", "g++-14", "clang++"):
        path = shutil.which(cand)
        if path:
            return path
    return None


def load_bvt33_pair8k_lib(
    so_path: Optional[str] = None,
    *,
    arch: Optional[str] = None,
    build_dir: Optional[str] = None,
) -> ctypes.CDLL:
    """Load (or JIT-compile via nvcc) the BVT v3.3 PAIR8K CUDA shared library."""
    if so_path is None:
        so_path = os.environ.get("BVT_V33_PAIR8K_SO", "")
    if not so_path:
        eff_arch = arch or (detect_cuda_arch() if torch.cuda.is_available() else "sm_120a")
        cu_src = Path(__file__).resolve().parent / "cuda" / "bvt_v33_pair8k_kernels.cu"
        compile_flags = [
            "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
            "--ptxas-options=-v,-warn-spills",
            f"-gencode=arch=compute_{eff_arch.replace('sm_', '')},code={eff_arch}",
        ]
        hasher = hashlib.sha256()
        hasher.update(cu_src.read_bytes())
        hasher.update(("\n".join(compile_flags)).encode("utf-8"))
        h = hasher.hexdigest()[:12]
        out_dir = Path(build_dir or os.environ.get("BVT_V33_BUILD_DIR", "/tmp/bvt_v33_pair8k_build"))
        out_dir.mkdir(parents=True, exist_ok=True)
        so_file = out_dir / f"libbvt_v33_pair8k_{eff_arch}_{h}.so"
        if not so_file.exists():
            nvcc = _find_nvcc()
            cmd = [nvcc]
            ccbin = _find_host_cxx()
            if ccbin:
                cmd.extend(["-ccbin", ccbin])
            cmd.extend(compile_flags)
            for inc in _find_cccl_includes():
                cmd.extend(["-I", inc])
            if "nvidia/cu13/bin/nvcc" in nvcc:
                cu13_inc = str(Path(nvcc).resolve().parents[1] / "include")
                if os.path.isdir(cu13_inc):
                    cmd.extend(["-I", cu13_inc])
            tmp_so = out_dir / f".tmp_{os.getpid()}_{so_file.name}"
            cmd.extend([str(cu_src), "-o", str(tmp_so)])
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                tmp_so.unlink(missing_ok=True)
                raise RuntimeError(f"nvcc build failed for BVT v3.3 PAIR8K:\n{res.stderr}")
            os.replace(tmp_so, so_file)
        so_path = str(so_file)

    if so_path not in _LOADED_LIBS:
        _LOADED_LIBS[so_path] = _configure_lib(ctypes.CDLL(so_path))
    return _LOADED_LIBS[so_path]


def _get_device_pair_h2(device: torch.device) -> torch.Tensor:
    key = str(device)
    if key not in _PAIR_H2_CACHE:
        _PAIR_H2_CACHE[key] = torch.from_numpy(PAIR8K_F32).to(device=device, dtype=torch.float16).contiguous()
    return _PAIR_H2_CACHE[key]


@torch.no_grad()
def quant_blk32_pair8k_cuda(
    target_blk32: torch.Tensor,
    h_diag32: torch.Tensor,
    rate_id: int,
    *,
    return_v_steps: bool = False,
    prev_v_steps: Optional[torch.Tensor] = None,
    hyst_tau: float = 0.0,
    wava_revs: int = 2,
    top_k_fallback: int = 8,
    lib: Optional[ctypes.CDLL] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run the zero-spill Blackwell CUDA O(S) WAVA encoder on `target_blk32 [N, 32]`."""
    rid = int(rate_id)
    if rid not in PAIR8K_RATE_SPECS:
        raise ValueError(f"Unsupported PAIR8K rate_id={rid}; expected one of {PAIR8K_MENU}")
    if not target_blk32.is_cuda:
        raise ValueError("quant_blk32_pair8k_cuda requires a CUDA tensor")

    dev = target_blk32.device
    inp = target_blk32.detach().float().contiguous()
    N = int(inp.shape[0])
    if N == 0:
        q_empty = torch.empty((0, 32), device=dev, dtype=torch.float32)
        v_empty = torch.empty((0, 16), device=dev, dtype=torch.uint8) if return_v_steps else None
        return q_empty, v_empty

    hd_norm = _normalize_h_diag(h_diag32, N, dev).contiguous()
    h_per_row = 1 if hd_norm.ndim == 2 else 0
    pair_h2 = _get_device_pair_h2(dev)

    Q_out = torch.empty((N, 32), device=dev, dtype=torch.float32)
    V_out = torch.empty((N, 16), device=dev, dtype=torch.uint8) if return_v_steps else None

    pv_c: Optional[torch.Tensor] = None
    hyst_bonus = 0.0
    if prev_v_steps is not None and hyst_tau > 0.0:
        pv_c = prev_v_steps.detach().to(device=dev, dtype=torch.uint8).contiguous()
        hyst_bonus = float(hyst_tau) * float(hd_norm.mean().clamp(min=1e-8).item())

    clib = lib or load_bvt33_pair8k_lib()
    stream = torch.cuda.current_stream(dev).cuda_stream
    rc = clib.bvt_v33_pair8k_encode_blk32_device(
        rid,
        inp.data_ptr(),
        hd_norm.data_ptr(),
        pair_h2.data_ptr(),
        0 if pv_c is None else pv_c.data_ptr(),
        float(hyst_bonus),
        Q_out.data_ptr(),
        0 if V_out is None else V_out.data_ptr(),
        N,
        int(wava_revs),
        int(top_k_fallback),
        h_per_row,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"bvt_v33_pair8k_encode_blk32_device failed rc={rc} rate={rid}")
    return Q_out, V_out


@torch.no_grad()
def unpack_pair8k_sb_cuda(
    codes_sb: torch.Tensor,
    rate_id: int,
    N: int,
    K: int,
    *,
    row_scale_fp16: Optional[torch.Tensor] = None,
    lib: Optional[ctypes.CDLL] = None,
) -> torch.Tensor:
    """Fast GPU unpacker from `(N16, K128)` super-block bytes -> FP32 `[N, K]` in `K32_PERM` order (supports 2.00-6.00 bpw)."""
    if not codes_sb.is_cuda:
        raise ValueError("unpack_pair8k_sb_cuda requires a CUDA tensor")
    dev = codes_sb.device
    rid = int(rate_id)
    sp = PAIR8K_RATE_SPECS[rid]
    c_u8 = codes_sb.detach().to(torch.uint8).contiguous()
    rs_c = None if row_scale_fp16 is None else row_scale_fp16.detach().to(device=dev, dtype=torch.float16).contiguous()
    if sp.is_dual2:
        n_sb = (N // 16) * (K // 128)
        sb_hi_b = pair8k_sb_bytes(sp.hi_rate)
        sb_lo_b = pair8k_sb_bytes(sp.lo_rate)
        sb_all = c_u8.reshape(n_sb, sb_hi_b + sb_lo_b)
        q_hi = unpack_pair8k_sb_cuda(sb_all[:, :sb_hi_b].contiguous(), sp.hi_rate, N, K, row_scale_fp16=None, lib=lib)
        q_lo = unpack_pair8k_sb_cuda(sb_all[:, sb_hi_b:].contiguous(), sp.lo_rate, N, K, row_scale_fp16=None, lib=lib)
        out = q_hi + float(2.0 ** (-sp.dual_shift)) * q_lo
        if rs_c is not None:
            out = out * rs_c.float()[:, None]
        return out
    out = torch.empty((N, K), device=dev, dtype=torch.float32)
    pair_h2 = _get_device_pair_h2(dev)
    clib = lib or load_bvt33_pair8k_lib()
    stream = torch.cuda.current_stream(dev).cuda_stream
    rc = clib.bvt_v33_pair8k_unpack_device(
        c_u8.data_ptr(),
        int(rate_id),
        pair_h2.data_ptr(),
        0 if rs_c is None else rs_c.data_ptr(),
        out.data_ptr(),
        int(N),
        int(K),
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"bvt_v33_pair8k_unpack_device failed rc={rc} rate={rate_id}")
    return out


def decode_pair8k_sb_host(
    codes_sb: np.ndarray | torch.Tensor,
    rate_id: int,
    N: int,
    K: int,
    *,
    row_scale_fp16: Optional[np.ndarray | torch.Tensor] = None,
    lib: Optional[ctypes.CDLL] = None,
) -> np.ndarray:
    """Bit-exact C host decoder from `(N16, K128)` super-block bytes -> FP32 `[N, K]` in `K32_PERM` order (supports 2.00-6.00 bpw)."""
    c_np = np.ascontiguousarray(
        codes_sb.detach().cpu().numpy() if isinstance(codes_sb, torch.Tensor) else codes_sb,
        dtype=np.uint8,
    )
    rid = int(rate_id)
    sp = PAIR8K_RATE_SPECS[rid]
    rs_np: Optional[np.ndarray] = None
    if row_scale_fp16 is not None:
        rs_np = np.ascontiguousarray(
            row_scale_fp16.detach().cpu().numpy() if isinstance(row_scale_fp16, torch.Tensor) else row_scale_fp16,
            dtype=np.float16,
        )
    if sp.is_dual2:
        n_sb = (N // 16) * (K // 128)
        sb_hi_b = pair8k_sb_bytes(sp.hi_rate)
        sb_lo_b = pair8k_sb_bytes(sp.lo_rate)
        sb_all = c_np.reshape(n_sb, sb_hi_b + sb_lo_b)
        q_hi = decode_pair8k_sb_host(sb_all[:, :sb_hi_b], sp.hi_rate, N, K, row_scale_fp16=None, lib=lib)
        q_lo = decode_pair8k_sb_host(sb_all[:, sb_hi_b:], sp.lo_rate, N, K, row_scale_fp16=None, lib=lib)
        out = q_hi + np.float32(2.0 ** (-sp.dual_shift)) * q_lo
        if rs_np is not None:
            out = out * rs_np.astype(np.float32)[:, None]
        return out
    pair_u16 = np.ascontiguousarray(PAIR8K_U16, dtype=np.uint16)
    out = np.empty((N, K), dtype=np.float32)
    clib = lib or load_bvt33_pair8k_lib()
    rc = clib.bvt_v33_pair8k_decode_host(
        c_np.ctypes.data,
        int(rate_id),
        pair_u16.ctypes.data,
        0 if rs_np is None else rs_np.view(np.uint16).ctypes.data,
        out.ctypes.data,
        int(N),
        int(K),
    )
    if rc != 0:
        raise RuntimeError(f"bvt_v33_pair8k_decode_host failed rc={rc} rate={rate_id}")
    return out


__all__ = [
    "decode_pair8k_sb_host",
    "load_bvt33_pair8k_lib",
    "quant_blk32_pair8k_cuda",
    "unpack_pair8k_sb_cuda",
]
