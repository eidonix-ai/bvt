# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""JIT / AOT loader and CUPTI-capturable ``torch.library.custom_op`` bridge for BVT v3.2.

Compiles ``bvt_v32_kernels.cu`` for Blackwell ``sm_120a`` (RTX PRO 6000 / GB202) and
``sm_121a`` (NVIDIA GB10 / DGX Spark) with ``-O3 -std=c++17 --ptxas-options=-v,-warn-spills``.
Zero device-global LUTs (`0` `.bss`, `0` `.nv.global`, zero host-init required!).
"""

from __future__ import annotations

import ctypes
from functools import cache
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

CUSTOM_OP_NAME: str = "flare::bvt_v32_moe_forward"
CUSTOM_OP_MUTATES_ARGS: tuple[str, ...] = ("output", "scratch")
SUPPORTED_SM_ARCHS: tuple[tuple[int, int], ...] = ((12, 0), (12, 1))

_LOADED_CUDA_LIB: ctypes.CDLL | None = None


def resolve_kernels_cu_path(explicit_path: Path | str | None = None) -> Path:
    """Locate ``bvt_v32_kernels.cu`` cleanly in either hyperflare-recipes or standalone bvt."""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    env_path = os.environ.get("BVT_V32_KERNELS_CU")
    if env_path:
        candidates.append(Path(env_path))
    here = Path(__file__).resolve().parent
    candidates.append(here / "csrc" / "bvt_v32_kernels.cu")
    candidates.append(here.parent / "trellis_residual" / "cuda" / "bvt_v32_kernels.cu")
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate bvt_v32_kernels.cu; checked: " + ", ".join(str(c) for c in candidates)
    )


def cuda_compile_flags(major: int, minor: int) -> list[str]:
    if (major, minor) not in SUPPORTED_SM_ARCHS:
        raise ValueError(f"BVT v3.2 requires Blackwell sm_120a or sm_121a, got sm_{major}{minor}")
    arch = f"{major}{minor}a"
    return [
        "-O3",
        "-std=c++17",
        "-lineinfo",
        f"-gencode=arch=compute_{arch},code=sm_{arch}",
        "--ptxas-options=-v,-warn-spills",
        "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
    ]


def _discover_cccl_include_paths() -> list[str]:
    extra_inc: list[str] = []
    for sp in sys.path:
        for rel in ("nvidia/cu13/include/cccl", "flashinfer/data/cccl/libcudacxx/include"):
            cand = Path(sp) / rel
            if cand.is_dir() and str(cand) not in extra_inc:
                extra_inc.append(str(cand))
        cu13 = Path(sp) / "nvidia/cu13"
        if not os.environ.get("CUDA_HOME") and (cu13 / "bin/nvcc").is_file():
            os.environ["CUDA_HOME"] = str(cu13)
            os.environ["PATH"] = f"{cu13 / 'bin'}:" + os.environ.get("PATH", "")
    for sys_cand in (
        Path("/usr/local/cuda/include/cccl"),
        Path("/usr/local/cuda-13.0/include/cccl"),
        Path("/usr/local/cuda/targets/sbsa-linux/include/cccl"),
        Path("/usr/local/cuda/targets/x86_64-linux/include/cccl"),
    ):
        if sys_cand.is_dir() and str(sys_cand) not in extra_inc:
            extra_inc.append(str(sys_cand))
    return extra_inc


def _bind_c_abi(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp, ci, csz = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
    lib.bvt_v32_scratch_bytes.argtypes = [ci, ci, ci, ci, ci]
    lib.bvt_v32_scratch_bytes.restype = csz
    lib.bvt_v32_encode_blk32_device.argtypes = [vp, vp, vp, ci, vp, vp, ci, vp]
    lib.bvt_v32_encode_blk32_device.restype = ci
    lib.bvt_v32_unpack_device.argtypes = [vp, vp, ci, vp, vp, ci, ci, vp]
    lib.bvt_v32_unpack_device.restype = ci
    lib.bvt_v32_decode_host.argtypes = [vp, vp, ci, vp, vp, ci, ci]
    lib.bvt_v32_decode_host.restype = None
    lib.bvt_v32_moe_forward.argtypes = [
        vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp,
        vp, vp, vp,
        vp, vp, vp,
        vp, csz,
        ci, ci, ci, ci, ci,
        ci, ci, ci, ci, ci, ci, ci,
        vp,
    ]
    lib.bvt_v32_moe_forward.restype = ci
    return lib


@cache
def _compile_or_load_so(cu_path_str: str, major: int, minor: int, cache_dir_str: str) -> str:
    env_so = os.environ.get("BVT_V32_SO", "")
    if env_so and Path(env_so).is_file():
        return env_so
    cu_path = Path(cu_path_str)
    src_hash = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:12]
    cache_dir = Path(cache_dir_str)
    cache_dir.mkdir(parents=True, exist_ok=True)
    arch = f"sm_{major}{minor}a"
    so_path = cache_dir / f"libbvt_v32_{arch}_{src_hash}.so"
    if so_path.is_file():
        return str(so_path)

    extra_inc = _discover_cccl_include_paths()
    nvcc = "nvcc"
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home and (Path(cuda_home) / "bin" / "nvcc").is_file():
        nvcc = str(Path(cuda_home) / "bin" / "nvcc")

    tmp_so = cache_dir / f".tmp_{os.getpid()}_{so_path.name}"
    cmd = [nvcc, "-shared", "-Xcompiler", "-fPIC", *cuda_compile_flags(major, minor)]
    for inc in extra_inc:
        cmd.extend(["-I", inc])
    cmd.extend([str(cu_path), "-o", str(tmp_so)])
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        tmp_so.unlink(missing_ok=True)
        raise RuntimeError(f"BVT v3.2 nvcc compile failed:\n{res.stderr}\n{res.stdout}")
    os.replace(tmp_so, so_path)
    return str(so_path)


def prepare(kernel_cache: Any = None, *, cu_path: Path | str | None = None) -> ctypes.CDLL:
    """Eagerly compile and load the BVT v3.2 Blackwell CUDA library BEFORE graph capture."""
    global _LOADED_CUDA_LIB
    if _LOADED_CUDA_LIB is not None:
        return _LOADED_CUDA_LIB
    if not _HAS_TORCH or not torch.cuda.is_available():
        raise RuntimeError("BVT v3.2 CUDA extension requires a Blackwell CUDA GPU")
    major, minor = torch.cuda.get_device_capability()
    resolved_cu = resolve_kernels_cu_path(cu_path)
    if kernel_cache is not None and not isinstance(kernel_cache, (str, Path)) and hasattr(kernel_cache, "root"):
        cache_dir = Path(kernel_cache.root) / "bvt_v32_moe"
    elif kernel_cache is not None and isinstance(kernel_cache, (str, Path)):
        cache_dir = Path(kernel_cache) / "bvt_v32_moe"
    else:
        cache_dir = Path(os.environ.get("BVT_V32_BUILD_DIR", Path(tempfile.gettempdir()) / "bvt_v32_ext"))
    so_path = _compile_or_load_so(str(resolved_cu), major, minor, str(cache_dir))
    _LOADED_CUDA_LIB = _bind_c_abi(ctypes.CDLL(so_path))
    return _LOADED_CUDA_LIB


def scratch_bytes_c(tokens: int, top_k: int, num_experts: int, hidden_in: int, intermediate: int) -> int:
    lib = prepare()
    return int(lib.bvt_v32_scratch_bytes(int(tokens), int(top_k), int(num_experts), int(hidden_in), int(intermediate)))


def _dispatch_bvt_v32_moe_forward(
    x: "torch.Tensor",
    topk_ids: "torch.Tensor",
    topk_weights: "torch.Tensor",
    w1_codes: "torch.Tensor",
    w1_offsets: "torch.Tensor",
    w1_rates: "torch.Tensor",
    w1_scales: "torch.Tensor",
    w1_sfb_delta: "torch.Tensor",
    w2_codes: "torch.Tensor",
    w2_offsets: "torch.Tensor",
    w2_rates: "torch.Tensor",
    w2_scales: "torch.Tensor",
    w2_sfb_delta: "torch.Tensor",
    output: "torch.Tensor",
    scratch: "torch.Tensor",
    act_type: int,
    hidden_in: int,
    intermediate: int,
    apply_h128_in: bool,
    apply_h128_mid: bool,
    per_route_out: bool,
    route_out_fp16: bool,
    enable_pdl: bool,
) -> None:
    lib = prepare()
    m_tok = int(topk_ids.shape[0])
    top_k = int(topk_ids.shape[1])
    num_e = int(w1_offsets.shape[0])
    stream = torch.cuda.current_stream(x.device).cuda_stream
    rc = lib.bvt_v32_moe_forward(
        w1_codes.data_ptr(),
        w1_offsets.data_ptr(),
        w1_rates.data_ptr(),
        w1_scales.data_ptr(),
        w1_sfb_delta.data_ptr() if w1_sfb_delta.numel() > 1 else 0,
        w2_codes.data_ptr(),
        w2_offsets.data_ptr(),
        w2_rates.data_ptr(),
        w2_scales.data_ptr(),
        w2_sfb_delta.data_ptr() if w2_sfb_delta.numel() > 1 else 0,
        x.data_ptr(),
        0,
        0,
        topk_ids.data_ptr(),
        topk_weights.data_ptr(),
        output.data_ptr(),
        scratch.data_ptr(),
        int(scratch.numel() * scratch.element_size()),
        m_tok,
        top_k,
        num_e,
        int(hidden_in),
        int(intermediate),
        int(act_type),
        int(apply_h128_in),
        int(apply_h128_mid),
        int(per_route_out),
        int(route_out_fp16),
        int(enable_pdl),
        -1,
        stream,
    )
    if rc != 0:
        raise RuntimeError(
            f"bvt_v32_moe_forward failed rc={rc} (M={m_tok}, K={top_k}, E={num_e}, "
            f"H={hidden_in}, I={intermediate}, act_type={act_type}, per_route={per_route_out}, fp16={route_out_fp16})"
        )


if _HAS_TORCH:

    @torch.library.custom_op(CUSTOM_OP_NAME, mutates_args=CUSTOM_OP_MUTATES_ARGS)
    def _bvt_v32_moe_forward_op(
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w1_codes: torch.Tensor,
        w1_offsets: torch.Tensor,
        w1_rates: torch.Tensor,
        w1_scales: torch.Tensor,
        w1_sfb_delta: torch.Tensor,
        w2_codes: torch.Tensor,
        w2_offsets: torch.Tensor,
        w2_rates: torch.Tensor,
        w2_scales: torch.Tensor,
        w2_sfb_delta: torch.Tensor,
        output: torch.Tensor,
        scratch: torch.Tensor,
        act_type: int,
        hidden_in: int,
        intermediate: int,
        apply_h128_in: bool,
        apply_h128_mid: bool,
        per_route_out: bool,
        route_out_fp16: bool,
        enable_pdl: bool,
    ) -> None:
        _dispatch_bvt_v32_moe_forward(
            x=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            w1_codes=w1_codes,
            w1_offsets=w1_offsets,
            w1_rates=w1_rates,
            w1_scales=w1_scales,
            w1_sfb_delta=w1_sfb_delta,
            w2_codes=w2_codes,
            w2_offsets=w2_offsets,
            w2_rates=w2_rates,
            w2_scales=w2_scales,
            w2_sfb_delta=w2_sfb_delta,
            output=output,
            scratch=scratch,
            act_type=act_type,
            hidden_in=hidden_in,
            intermediate=intermediate,
            apply_h128_in=apply_h128_in,
            apply_h128_mid=apply_h128_mid,
            per_route_out=per_route_out,
            route_out_fp16=route_out_fp16,
            enable_pdl=enable_pdl,
        )

    @_bvt_v32_moe_forward_op.register_fake
    def _fake_bvt_v32_moe_forward_op(*args, **kwargs):
        del args, kwargs


def run_bvt_v32_moe_forward(
    *,
    x: Any,
    topk_ids: Any,
    topk_weights: Any,
    w1_codes: Any,
    w1_offsets: Any,
    w1_rates: Any,
    w1_scales: Any,
    w1_sfb_delta: Any,
    w2_codes: Any,
    w2_offsets: Any,
    w2_rates: Any,
    w2_scales: Any,
    w2_sfb_delta: Any,
    output: Any,
    scratch: Any,
    act_type: int,
    hidden_in: int,
    intermediate: int,
    apply_h128_in: bool = True,
    apply_h128_mid: bool = True,
    per_route_out: bool = False,
    route_out_fp16: bool = False,
    enable_pdl: bool = True,
) -> None:
    """Invoke the CUPTI-capturable ``flare::bvt_v32_moe_forward`` custom op."""
    if not _HAS_TORCH:
        raise RuntimeError("torch is required for run_bvt_v32_moe_forward")
    torch.ops.flare.bvt_v32_moe_forward(
        x,
        topk_ids,
        topk_weights,
        w1_codes,
        w1_offsets,
        w1_rates,
        w1_scales,
        w1_sfb_delta,
        w2_codes,
        w2_offsets,
        w2_rates,
        w2_scales,
        w2_sfb_delta,
        output,
        scratch,
        int(act_type),
        int(hidden_in),
        int(intermediate),
        bool(apply_h128_in),
        bool(apply_h128_mid),
        bool(per_route_out),
        bool(route_out_fp16),
        bool(enable_pdl),
    )
