# SPDX-License-Identifier: Apache-2.0
"""Shared Blackwell CUDA (`nvcc`) JIT compiler and loader for BVT libraries."""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import torch


def find_nvcc() -> str:
    """Locate `nvcc` across `CUDA_HOME`, installed `nvidia/cu13` wheels, `PATH`, and `/usr/local/cuda*`."""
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


def find_cccl_includes() -> List[str]:
    """Locate CCCL / libcudacxx include paths needed by CUDA 13 headers."""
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


def find_host_cxx() -> Optional[str]:
    """Return an explicit C++ compiler for `-ccbin` if available (avoids gcc/g++ mismatch)."""
    env_cxx = os.environ.get("BVT_NVCC_CCBIN") or os.environ.get("CXX")
    if env_cxx and shutil.which(env_cxx):
        return shutil.which(env_cxx)
    for cand in ("g++", "g++-13", "g++-12", "g++-14", "clang++"):
        path = shutil.which(cand)
        if path:
            return path
    return None


def compile_and_load_cuda_so(
    *,
    cu_src: Path,
    lib_prefix: str,
    env_so_vars: Sequence[str],
    env_build_dir_var: str,
    default_build_dir: str,
    configure_fn: Callable[[ctypes.CDLL], ctypes.CDLL],
    cache: Dict[str, ctypes.CDLL],
    so_path: Optional[str] = None,
    arch: Optional[str] = None,
    default_arch: str = "sm_120a",
    detect_arch_fn: Optional[Callable[[], str]] = None,
    build_dir: Optional[str] = None,
    extra_flags: Sequence[str] = (),
) -> ctypes.CDLL:
    """Compile (cached by source + flags SHA-256 with atomic rename) and load a CUDA `.so`."""
    if not so_path:
        for ev in env_so_vars:
            val = os.environ.get(ev, "")
            if val:
                so_path = val
                break
    if not so_path:
        if arch:
            eff_arch = arch
        elif torch.cuda.is_available() and detect_arch_fn is not None:
            eff_arch = detect_arch_fn()
        else:
            eff_arch = default_arch
        compile_flags = [
            "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
            "--ptxas-options=-v,-warn-spills",
            "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
            *extra_flags,
            f"-gencode=arch=compute_{eff_arch.replace('sm_', '')},code={eff_arch}",
        ]
        hasher = hashlib.sha256()
        hasher.update(cu_src.read_bytes())
        hasher.update(("\n".join(compile_flags)).encode("utf-8"))
        h = hasher.hexdigest()[:12]
        out_dir = Path(build_dir or os.environ.get(env_build_dir_var, default_build_dir))
        out_dir.mkdir(parents=True, exist_ok=True)
        so_file = out_dir / f"{lib_prefix}_{eff_arch}_{h}.so"
        if not so_file.exists():
            nvcc = find_nvcc()
            cmd = [nvcc]
            ccbin = find_host_cxx()
            if ccbin:
                cmd.extend(["-ccbin", ccbin])
            cmd.extend(compile_flags)
            for inc in find_cccl_includes():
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
                raise RuntimeError(f"nvcc build failed for {cu_src.name}:\n{res.stderr}")
            os.replace(tmp_so, so_file)
        so_path = str(so_file)

    if so_path not in cache:
        cache[so_path] = configure_fn(ctypes.CDLL(so_path))
    return cache[so_path]
