# SPDX-License-Identifier: Apache-2.0
"""Python Packer & Blackwell CUDA Runner for BVT v3.2
(Zero-SMEM + 2-bit per-32 delta-UE8M0 sfb + Hybrid R400_DUAL2).

Pure `src/trellis_residual/` implementation (zero external codec imports).
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from .bvt_v32 import (
    BVT32_RATE_SPECS,
    RATE_DUAL2,
    RATE_ID_MAP,
    RATE_ID_TO_B,
    RATE_ID_TO_NAME,
    detect_cuda_arch,
    encode_bvt32_matrix,
    pack_sfb_delta_bytes_np,
    pack_u_steps_to_tile_words_np,
    rate_sb_bytes,
)


def _configure_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp, ci, csz = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
    lib.bvt_v32_scratch_bytes.argtypes = [ci, ci, ci, ci, ci]
    lib.bvt_v32_scratch_bytes.restype = csz
    lib.bvt_v32_encode_blk32_device.argtypes = [vp, vp, vp, ci, vp, vp, ci, vp]
    lib.bvt_v32_encode_blk32_device.restype = ci
    if hasattr(lib, "bvt_v32_encode_blk32_wava_device"):
        lib.bvt_v32_encode_blk32_wava_device.argtypes = [vp, vp, vp, ci, vp, vp, ci, ci, vp]
        lib.bvt_v32_encode_blk32_wava_device.restype = ci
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


_LOADED_LIBS: Dict[str, ctypes.CDLL] = {}


def _find_cccl_includes() -> List[str]:
    incs: List[str] = []
    for sp in sys.path:
        for rel in ("nvidia/cu13/include/cccl", "flashinfer/data/cccl/libcudacxx/include"):
            p = Path(sp) / rel
            if p.is_dir() and str(p) not in incs:
                incs.append(str(p))
    for p in (
        Path("/usr/local/cuda/include/cccl"),
        Path("/usr/local/cuda-13.0/include/cccl"),
        Path("/usr/local/cuda/targets/x86_64-linux/include/cccl"),
        Path("/usr/local/cuda/targets/sbsa-linux/include/cccl"),
    ):
        if p.is_dir() and str(p) not in incs:
            incs.append(str(p))
    return incs


def load_bvt32_lib(
    so_path: Optional[str] = None,
    *,
    arch: Optional[str] = None,
    build_dir: Optional[str] = None,
) -> ctypes.CDLL:
    """Load (or compile if needed) the BVT v3.2 CUDA shared library."""
    if so_path is None:
        so_path = os.environ.get("BVT_V32_SO", "") or os.environ.get("BVT_V32_LIB", "")
    if not so_path:
        eff_arch = arch or (detect_cuda_arch() if torch.cuda.is_available() else "sm_120a")
        cu_src = Path(__file__).resolve().parent / "cuda" / "bvt_v32_kernels.cu"
        compile_flags = [
            "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
            "--ptxas-options=-v,-warn-spills",
            "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
            f"-gencode=arch=compute_{eff_arch.replace('sm_', '')},code={eff_arch}",
        ]
        hasher = hashlib.sha256()
        hasher.update(cu_src.read_bytes())
        hasher.update(("\n".join(compile_flags)).encode("utf-8"))
        h = hasher.hexdigest()[:12]
        out_dir = Path(build_dir or os.environ.get("BVT_V32_BUILD_DIR", "/tmp/bvt_v32_build"))
        out_dir.mkdir(parents=True, exist_ok=True)
        so_file = out_dir / f"libbvt_v32_{eff_arch}_{h}.so"
        if not so_file.exists():
            import shutil
            nvcc = None
            cuda_home = os.environ.get("CUDA_HOME", "")
            if cuda_home and os.path.isfile(os.path.join(cuda_home, "bin", "nvcc")):
                nvcc = os.path.join(cuda_home, "bin", "nvcc")
            if nvcc is None:
                for sp in sys.path:
                    cand = os.path.join(sp, "nvidia", "cu13", "bin", "nvcc")
                    if os.path.isfile(cand):
                        nvcc = cand
                        break
            if nvcc is None:
                nvcc = shutil.which("nvcc")
            if nvcc is None and os.path.isfile("/usr/local/cuda/bin/nvcc"):
                nvcc = "/usr/local/cuda/bin/nvcc"
            cmd = [nvcc or "nvcc", *compile_flags]
            for inc in _find_cccl_includes():
                cmd.extend(["-I", inc])
            if nvcc and "nvidia/cu13/bin/nvcc" in nvcc:
                cu13_inc = str(Path(nvcc).resolve().parents[1] / "include")
                if os.path.isdir(cu13_inc):
                    cmd.extend(["-I", cu13_inc])
            cmd.extend([str(cu_src), "-o", str(so_file)])
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"nvcc build failed:\n{res.stderr}")
        so_path = str(so_file)

    if so_path not in _LOADED_LIBS:
        _LOADED_LIBS[so_path] = _configure_lib(ctypes.CDLL(so_path))
    return _LOADED_LIBS[so_path]


# =============================================================================
# Bit-Exact Super-Block Packer: `[N, K//32, 4]` (or `[N, K//32, 2, 4]` for DUAL2)
# =============================================================================

def pack_bvt32_sb_bytes(tile_words_u32: np.ndarray | torch.Tensor, rate_id: int) -> np.ndarray:
    """Pack lane-tile circular bitstreams into coalesced `(N16, K128)` SB bytes across all 9 rates (`0..8`)."""
    if isinstance(tile_words_u32, torch.Tensor):
        w_u32 = tile_words_u32.detach().cpu().numpy().astype(np.uint32, copy=False)
    else:
        w_u32 = np.asarray(tile_words_u32, dtype=np.uint32)

    rid = int(rate_id)
    if rid == RATE_DUAL2:
        assert w_u32.ndim == 4 and w_u32.shape[2:] == (2, 4), f"RATE=8 DUAL2 expects [N, K//32, 2, 4], got {w_u32.shape}"
        N, n_blk32 = w_u32.shape[0], w_u32.shape[1]
        n_n16, n_k128 = N // 16, (n_blk32 * 32) // 128
        hi_sb = pack_bvt32_sb_bytes(w_u32[:, :, 0, :], 1).reshape(n_n16, n_k128, 512)
        lo_sb = pack_bvt32_sb_bytes(w_u32[:, :, 1, :], 1).reshape(n_n16, n_k128, 512)
        out = np.concatenate([hi_sb, lo_sb], axis=2)  # [n_n16, n_k128, 1024]
        return np.ascontiguousarray(out.reshape(-1))

    assert w_u32.ndim == 3 and w_u32.shape[2] == 4, f"Expected [N, K//32, 4], got {w_u32.shape}"
    N, n_blk32, _ = w_u32.shape
    K = n_blk32 * 32
    assert N % 16 == 0 and K % 128 == 0, f"Expected N%16==0, K%128==0, got {(N, K)}"
    n_n16, n_k128 = N // 16, K // 128
    B = RATE_ID_TO_B[rid]
    sb_b = 32 * B

    arr = np.ascontiguousarray(
        w_u32.reshape(n_n16, 2, 8, n_k128, 4, 4).transpose(0, 3, 1, 2, 4, 5)
    ).reshape(n_n16, n_k128, 2, 32, 4)
    a = arr[:, :, 0, :, :]
    b = arr[:, :, 1, :, :]

    out = np.zeros((n_n16, n_k128, sb_b), dtype=np.uint8)
    if B == 14:
        out[:, :, 0:256] = np.stack([a[..., 0], b[..., 0]], axis=-1).astype(np.uint32).view(np.uint8).reshape(n_n16, n_k128, 256)
        m16 = (a[..., 1] & 0xFFFF) | ((b[..., 1] & 0xFFFF) << 16)
        out[:, :, 256:384] = m16.astype(np.uint32).view(np.uint8).reshape(n_n16, n_k128, 128)
        h8 = ((a[..., 1] >> 16) & 0xFF) | (((b[..., 1] >> 16) & 0xFF) << 8)
        out[:, :, 384:448] = h8.astype(np.uint16).view(np.uint8).reshape(n_n16, n_k128, 64)
    else:
        out[:, :, 0:512] = np.stack([a[..., 0], a[..., 1], b[..., 0], b[..., 1]], axis=-1).astype(np.uint32).view(np.uint8).reshape(n_n16, n_k128, 512)
        if B == 16:
            pass
        elif B == 18:
            e8 = (a[..., 2] & 0xFF) | ((b[..., 2] & 0xFF) << 8)
            out[:, :, 512:576] = e8.astype(np.uint16).view(np.uint8).reshape(n_n16, n_k128, 64)
        elif B == 20:
            e16 = (a[..., 2] & 0xFFFF) | ((b[..., 2] & 0xFFFF) << 16)
            out[:, :, 512:640] = e16.astype(np.uint32).view(np.uint8).reshape(n_n16, n_k128, 128)
        elif B == 22:
            e16 = (a[..., 2] & 0xFFFF) | ((b[..., 2] & 0xFFFF) << 16)
            e8 = ((a[..., 2] >> 16) & 0xFF) | (((b[..., 2] >> 16) & 0xFF) << 8)
            out[:, :, 512:640] = e16.astype(np.uint32).view(np.uint8).reshape(n_n16, n_k128, 128)
            out[:, :, 640:704] = e8.astype(np.uint16).view(np.uint8).reshape(n_n16, n_k128, 64)
        elif B == 24:
            out[:, :, 512:768] = np.stack([a[..., 2], b[..., 2]], axis=-1).astype(np.uint32).view(np.uint8).reshape(n_n16, n_k128, 256)
        elif B == 28:
            out[:, :, 512:768] = np.stack([a[..., 2], b[..., 2]], axis=-1).astype(np.uint32).view(np.uint8).reshape(n_n16, n_k128, 256)
            h16 = (a[..., 3] & 0xFFFF) | ((b[..., 3] & 0xFFFF) << 16)
            out[:, :, 768:896] = h16.astype(np.uint32).view(np.uint8).reshape(n_n16, n_k128, 128)
        elif B == 32:
            out[:, :, 512:1024] = np.stack([a[..., 2], a[..., 3], b[..., 2], b[..., 3]], axis=-1).astype(np.uint32).view(np.uint8).reshape(n_n16, n_k128, 512)
        else:
            raise ValueError(f"Unsupported B={B} for rate_id={rid}")

    return np.ascontiguousarray(out.reshape(-1))


def pack_bvt32_from_enc(enc: Dict[str, Any]) -> Dict[str, Any]:
    rate_id = int(enc["rate_id"])
    codes_sb = pack_bvt32_sb_bytes(enc["tile_words_u32"], rate_id)
    sfb_d2 = np.ascontiguousarray(enc["sfb_delta_bytes"], dtype=np.uint8)
    rs_fp16 = enc["row_scale_fp16"].detach().cpu().to(torch.float16).contiguous()
    return {
        "codes": codes_sb,
        "sfb_delta": sfb_d2,
        "row_scale_fp16": rs_fp16,
        "rate_id": rate_id,
        "W_k32_ref": enc["W_k32_ref"].detach().cpu().float(),
    }


def make_real_encoded_bvt32_template(
    N: int,
    K: int,
    rate_id: int,
    device: torch.device,
    *,
    seed: int = 42,
    scale_iters: int = 1,
    fuse_w2_h512: bool = False,
) -> Dict[str, Any]:
    g = torch.Generator(device=device).manual_seed(seed)
    W = torch.randn((N, K), device=device, dtype=torch.float32, generator=g) * 0.05
    # Inject realistic mild block-scale variation so delta2 exercises all {0,1,2,3}
    blk_s = torch.exp2(torch.randint(0, 3, (N, K // 32, 1), device=device, generator=g).float())
    W = (W.reshape(N, K // 32, 32) * blk_s).reshape(N, K)
    enc = encode_bvt32_matrix(
        W,
        rate_id,
        H_in=None,
        scale_iters=scale_iters,
        apply_h128=True,
        fuse_w2_h512=fuse_w2_h512,
        qmma_col_order=True,
        verify_e2m1=True,
        enable_delta2=True,
    )
    return pack_bvt32_from_enc(enc)


class BVT32MoEBank:
    """GPU weight bank & runner for BVT v3.2 MoE (DS41 SwiGLU + Flash-422B clamped_relu2)."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        device: torch.device,
        *,
        num_e: int,
        hidden: int,
        inter: int,
        top_k: int = 6,
        act_type: int = 1,
        w1_rates: Optional[Sequence[int]] = None,
        w2_rates: Optional[Sequence[int]] = None,
        build_cpu_ref: bool = False,
        real_encode: bool = True,
        max_m: int = 8192,
        seed: int = 1234,
        w1_packed_list: Optional[List[Dict[str, Any]]] = None,
        w2_packed_list: Optional[List[Dict[str, Any]]] = None,
    ):
        self.lib = lib
        self.device = device
        self.E = int(num_e)
        self.H = int(hidden)
        self.I = int(inter)
        self.act_type = int(act_type)
        self.FC1 = (2 * self.I) if self.act_type == 1 else self.I
        self.top_k = int(top_k)

        def _default_rates() -> List[int]:
            if self.E == 384:
                # Realistic 2.500 bpw DS41 90/10 mixed-rate incl. +0.0625 bpw delta2 & ~10% R400_DUAL2!
                # 38 x R400_DUAL2(8) + 216 x R225(2) + 130 x R200(1) -> code=2.369 + delta2=0.0625 + rs=0.0067 = ~2.438..2.50
                return [8] * 38 + [3] * 86 + [2] * 140 + [1] * (384 - 38 - 86 - 140)
            return [e % 9 for e in range(self.E)]

        r1_list = [int(r) for r in (w1_rates if w1_rates is not None else _default_rates())]
        r2_list = [int(r) for r in (w2_rates if w2_rates is not None else r1_list)]
        assert len(r1_list) == self.E and len(r2_list) == self.E

        def build_mat(
            N: int,
            K: int,
            s_seed: int,
            rates_in: List[int],
            packed_list: Optional[List[Dict[str, Any]]],
        ):
            n_n16, n_k128 = N // 16, K // 128
            d2_per_exp = n_n16 * n_k128 * 16
            rates_np = np.array(rates_in, dtype=np.uint8)
            offs = np.zeros(self.E, dtype=np.int64)
            cur = 0
            for e in range(self.E):
                r = int(rates_np[e]) if packed_list is None else int(packed_list[e]["rate_id"])
                rates_np[e] = r
                offs[e] = cur
                eb = n_n16 * n_k128 * rate_sb_bytes(r)
                assert eb % 64 == 0
                cur += eb

            rs_np = np.empty((self.E, N), dtype=np.float16)
            d2_np = np.zeros((self.E, d2_per_exp), dtype=np.uint8)
            ref_w = np.empty((self.E, N, K), dtype=np.float32) if build_cpu_ref else None

            if packed_list is not None:
                codes_np = np.zeros((cur,), dtype=np.uint8)
                for e in range(self.E):
                    pk = packed_list[e]
                    c_arr = pk["codes"]
                    codes_np[offs[e] : offs[e] + c_arr.size] = c_arr
                    d2_np[e] = pk["sfb_delta"].reshape(d2_per_exp)
                    rs_np[e] = pk["row_scale_fp16"].detach().cpu().numpy().astype(np.float16)
                    if build_cpu_ref and ref_w is not None:
                        lib.bvt_v32_decode_host(
                            c_arr.ctypes.data, d2_np[e].ctypes.data, int(rates_np[e]),
                            rs_np[e].view(np.uint16).ctypes.data,
                            ref_w[e].ctypes.data, N, K,
                        )
                codes_t = torch.from_numpy(codes_np).to(device)
            elif build_cpu_ref:
                codes_np = np.zeros((cur,), dtype=np.uint8)
                for e in range(self.E):
                    r = int(rates_np[e])
                    pk = make_real_encoded_bvt32_template(N, K, r, device, seed=s_seed + e * 31 + 1)
                    c_arr = pk["codes"]
                    codes_np[offs[e] : offs[e] + c_arr.size] = c_arr
                    d2_np[e] = pk["sfb_delta"].reshape(d2_per_exp)
                    rs_np[e] = pk["row_scale_fp16"].numpy()
                    assert ref_w is not None
                    lib.bvt_v32_decode_host(
                        c_arr.ctypes.data, d2_np[e].ctypes.data, r,
                        rs_np[e].view(np.uint16).ctypes.data,
                        ref_w[e].ctypes.data, N, K,
                    )
                codes_t = torch.from_numpy(codes_np).to(device)
            else:
                tmpl_c: Dict[int, torch.Tensor] = {}
                tmpl_d2: Dict[int, np.ndarray] = {}
                tmpl_rs: Dict[int, np.ndarray] = {}
                for r in sorted(set(int(x) for x in rates_np)):
                    if real_encode:
                        pk = make_real_encoded_bvt32_template(N, K, r, device, seed=s_seed + r * 97 + 3, scale_iters=1)
                        tmpl_c[r] = torch.from_numpy(pk["codes"]).to(device)
                        tmpl_d2[r] = pk["sfb_delta"].reshape(d2_per_exp)
                        tmpl_rs[r] = pk["row_scale_fp16"].numpy()
                    else:
                        rng = np.random.default_rng(s_seed + r * 97 + 3)
                        sp = BVT32_RATE_SPECS[r]
                        if sp.is_dual2:
                            u_st = rng.integers(0, 1 << 8, size=(N, K // 32, 2, 8), dtype=np.uint32)
                        else:
                            max_u = (1 << sp.k_step) if sp.k_step > 0 else 65536
                            u_st = rng.integers(0, max_u, size=(N, K // 32, 8), dtype=np.uint32)
                        tw = pack_u_steps_to_tile_words_np(u_st, r)
                        tmpl_c[r] = torch.from_numpy(pack_bvt32_sb_bytes(tw, r)).to(device)
                        tmpl_d2[r] = rng.integers(0, 256, size=(d2_per_exp,), dtype=np.uint8)
                        tmpl_rs[r] = rng.uniform(0.01, 0.04, size=(N,)).astype(np.float16)

                codes_t = torch.empty((cur,), dtype=torch.uint8, device=device)
                for e in range(self.E):
                    r = int(rates_np[e])
                    t = tmpl_c[r]
                    codes_t[offs[e] : offs[e] + t.numel()].copy_(t)
                    d2_np[e] = tmpl_d2[r]
                    rs_np[e] = tmpl_rs[r]

            payload_exact = sum(n_n16 * n_k128 * rate_sb_bytes(int(r)) for r in rates_np)
            align_pad = int(cur) - int(payload_exact)
            return (
                codes_t,
                torch.from_numpy(offs).to(device),
                torch.from_numpy(rates_np.copy()).to(device),
                torch.from_numpy(rs_np).to(device),
                torch.from_numpy(d2_np.reshape(-1)).to(device),
                ref_w,
                {"payload_bytes": int(payload_exact), "align_pad_bytes": int(align_pad)},
            )

        self.w1_c, self.w1_o, self.w1_r, self.w1_rs, self.w1_d2, self.w1_ref, self._w1_meta = build_mat(
            self.FC1, self.H, seed + 11, r1_list, w1_packed_list
        )
        self.w2_c, self.w2_o, self.w2_r, self.w2_rs, self.w2_d2, self.w2_ref, self._w2_meta = build_mat(
            self.H, self.I, seed + 29, r2_list, w2_packed_list
        )
        sbytes = int(lib.bvt_v32_scratch_bytes(max_m, self.top_k, self.E, self.H, self.I))
        self.scratch = torch.empty((sbytes,), dtype=torch.uint8, device=device)

    def byte_ledger(self) -> Dict[str, Any]:
        def _nbytes(t: torch.Tensor) -> int:
            return int(t.numel() * t.element_size())

        payload_bytes = self._w1_meta["payload_bytes"] + self._w2_meta["payload_bytes"]
        align_pad_bytes = self._w1_meta["align_pad_bytes"] + self._w2_meta["align_pad_bytes"]
        codes_bytes = _nbytes(self.w1_c) + _nbytes(self.w2_c)
        assert codes_bytes == payload_bytes + align_pad_bytes
        sfb_delta_bytes = _nbytes(self.w1_d2) + _nbytes(self.w2_d2)
        row_scale_bytes = _nbytes(self.w1_rs) + _nbytes(self.w2_rs)
        offsets_bytes = _nbytes(self.w1_o) + _nbytes(self.w2_o)
        rates_bytes = _nbytes(self.w1_r) + _nbytes(self.w2_r)
        total_resident_bytes = codes_bytes + sfb_delta_bytes + row_scale_bytes + offsets_bytes + rates_bytes
        total_weights = self.E * (self.FC1 * self.H + self.H * self.I)
        return {
            "scale_mode": "s0_delta2",
            "num_experts": self.E,
            "hidden": self.H,
            "inter": self.I,
            "act_type": self.act_type,
            "total_weights": int(total_weights),
            "payload_bytes": int(payload_bytes),
            "sfb_delta_bytes": int(sfb_delta_bytes),
            "align_pad_bytes": int(align_pad_bytes),
            "row_scale_bytes": int(row_scale_bytes),
            "offsets_bytes": int(offsets_bytes),
            "rates_bytes": int(rates_bytes),
            "total_resident_bytes": int(total_resident_bytes),
            "code_bpw": round(8.0 * payload_bytes / total_weights, 6),
            "sfb_delta_bpw": round(8.0 * sfb_delta_bytes / total_weights, 6),
            "effective_bpw": round(8.0 * total_resident_bytes / total_weights, 6),
        }

    def forward(
        self,
        x_bf16: Optional[torch.Tensor],
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        y_out: torch.Tensor,
        *,
        prepacked_a: Optional[torch.Tensor] = None,
        prepacked_sf: Optional[torch.Tensor] = None,
        apply_h128_in: bool = True,
        apply_h128_mid: bool = True,
        per_route_out: bool = False,
        route_out_fp16: bool = False,
        enable_pdl: bool = True,
        force_regime: int = -1,
    ) -> None:
        M = int(topk_ids.shape[0])
        stream = torch.cuda.current_stream(self.device).cuda_stream
        rc = self.lib.bvt_v32_moe_forward(
            self.w1_c.data_ptr(), self.w1_o.data_ptr(), self.w1_r.data_ptr(), self.w1_rs.data_ptr(), self.w1_d2.data_ptr(),
            self.w2_c.data_ptr(), self.w2_o.data_ptr(), self.w2_r.data_ptr(), self.w2_rs.data_ptr(), self.w2_d2.data_ptr(),
            0 if x_bf16 is None else x_bf16.data_ptr(),
            0 if prepacked_a is None else prepacked_a.data_ptr(),
            0 if prepacked_sf is None else prepacked_sf.data_ptr(),
            topk_ids.data_ptr(), topk_weights.data_ptr(), y_out.data_ptr(),
            self.scratch.data_ptr(), self.scratch.numel(),
            M, self.top_k, self.E, self.H, self.I,
            self.act_type,
            int(apply_h128_in), int(apply_h128_mid), int(per_route_out), int(route_out_fp16),
            int(enable_pdl), int(force_regime),
            stream,
        )
        if rc != 0:
            raise RuntimeError(
                f"bvt_v32_moe_forward failed rc={rc} (M={M}, regime={force_regime}, act_type={self.act_type})"
            )


__all__ = [
    "BVT32MoEBank",
    "RATE_DUAL2",
    "RATE_ID_MAP",
    "RATE_ID_TO_B",
    "RATE_ID_TO_NAME",
    "load_bvt32_lib",
    "make_real_encoded_bvt32_template",
    "pack_bvt32_from_enc",
    "pack_bvt32_sb_bytes",
    "rate_sb_bytes",
]
