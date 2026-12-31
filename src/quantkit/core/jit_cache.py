# SPDX-License-Identifier: Apache-2.0
"""Flock-safe `~/.cache/quantkit/` CUDA kernel JIT compiler reusing `trellis_residual._cuda_jit`."""
from __future__ import annotations

import fcntl
import hashlib
import os
import subprocess
from pathlib import Path
from typing import Optional, Sequence, Tuple

import torch

from trellis_residual._cuda_jit import find_cccl_includes, find_host_cxx, find_nvcc


def default_cache_dir() -> Path:
    raw = os.environ.get("QUANTKIT_CACHE_DIR", "~/.cache/quantkit")
    return Path(raw).expanduser()


def detect_cuda_arch(device: Optional[torch.device] = None) -> str:
    override = os.environ.get("QUANTKIT_CUDA_ARCH", "").strip()
    if override:
        return override
    if not torch.cuda.is_available():
        return "cpu"
    dev = device if (device is not None and device.type == "cuda") else torch.device("cuda:0")
    major, minor = torch.cuda.get_device_capability(dev)
    if (major, minor) == (12, 0):
        return "sm_120a"
    if (major, minor) == (12, 1):
        return "sm_121a"
    if (major, minor) == (10, 0):
        return "sm_100a"
    if (major, minor) == (9, 0):
        return "sm_90a"
    return f"sm_{major}{minor}"


def _nvcc_version_string(nvcc_bin: str) -> str:
    try:
        res = subprocess.run([nvcc_bin, "--version"], check=True, capture_output=True, text=True)
        return res.stdout.strip()
    except Exception:
        return "unknown"


def compute_kernel_cache_key(
    cu_path: Path,
    *,
    arch: str,
    flags: Sequence[str],
    nvcc_version: str,
    extra_headers: Sequence[Path] = (),
) -> str:
    h = hashlib.sha256()
    h.update(cu_path.read_bytes())
    for hdr in sorted(extra_headers):
        if hdr.is_file():
            h.update(hdr.name.encode("utf-8") + b"\0" + hdr.read_bytes())
    h.update(f"\narch={arch}\nnvcc={nvcc_version}\n".encode("utf-8"))
    h.update("\n".join(flags).encode("utf-8"))
    return h.hexdigest()[:24]


def compile_cached_cuda_so(
    *,
    protocol_name: str,
    kernel_name: str,
    cu_path: Path,
    arch: Optional[str] = None,
    cache_dir: Optional[Path] = None,
    extra_flags: Sequence[str] = (),
    extra_include_dirs: Sequence[Path] = (),
    extra_headers: Sequence[Path] = (),
) -> Path:
    """Compile a CUDA `.cu` into `~/.cache/quantkit/kernels/<protocol>/<arch>/<name>_<hash>.so`.

    Uses POSIX `fcntl.flock` + atomic `os.replace()` so spawned multi-GPU workers never race.
    """
    eff_arch = arch or detect_cuda_arch()
    if eff_arch == "cpu":
        raise RuntimeError("Cannot JIT-compile CUDA kernel when no CUDA device or QUANTKIT_CUDA_ARCH is set")

    nvcc_bin = find_nvcc()
    nvcc_ver = _nvcc_version_string(nvcc_bin)
    ccbin = find_host_cxx()
    cccl_incs = find_cccl_includes()

    flags = ["-O3", "-std=c++17", f"-arch={eff_arch}", "-shared", "-Xcompiler", "-fPIC", *extra_flags]
    key = compute_kernel_cache_key(
        cu_path, arch=eff_arch, flags=flags, nvcc_version=nvcc_ver, extra_headers=extra_headers
    )
    root = (cache_dir or default_cache_dir()) / "kernels" / protocol_name / eff_arch
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{kernel_name}_{key}.so"
    if target.is_file():
        return target

    lock_path = root / f".{kernel_name}_{key}.lock"
    with lock_path.open("w", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            if target.is_file():
                return target
            tmp_so = root / f".tmp_{kernel_name}_{key}.{os.getpid()}.so"
            cmd = [nvcc_bin]
            if ccbin:
                cmd.extend(["-ccbin", ccbin])
            cmd.extend(flags)
            for inc in cccl_incs:
                cmd.extend(["-I", str(inc)])
            for inc_p in extra_include_dirs:
                cmd.extend(["-I", str(inc_p)])
            if "nvidia/cu13/bin/nvcc" in nvcc_bin:
                cu13_inc = Path(nvcc_bin).resolve().parents[1] / "include"
                if cu13_inc.is_dir():
                    cmd.extend(["-I", str(cu13_inc)])
            cmd.extend([str(cu_path), "-o", str(tmp_so)])
            subprocess.run(cmd, check=True)
            os.replace(tmp_so, target)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    return target
