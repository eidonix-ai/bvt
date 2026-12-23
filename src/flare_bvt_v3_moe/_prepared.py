# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared CUDA-graph-safe Zero-SMEM BVT v3.1 MoE module matching ``PreparedRoutedExperts``.

Drops 1-to-1 into ``hyperflare_recipes/components/bvt_v3_moe/_prepared.py`` with:
  - Shared ``ScratchArena`` reservation + ``register_finalizer`` + ``disposable_tensors()``
    for zero duplicate per-layer scratch bloat.
  - Uniform ``(1,)`` zero-copy code views so Inductor ``GuardManager`` reuses compiled layer
    forwards across variable-rate layers with ``0 B`` padding.
  - CUPTI-capturable ``flare::bvt_v3_moe_forward`` with zero host syncs and strict ``-1`` guard.
  - Native ``per_route_out=True, route_out_fp16=True`` Stage-2 mode plugging directly into
    unmodified stock ``b12x.moe.persistent.launch_trellismx_{pre,post}_ffn`` when
    ``w2_output_h512_fused=True`` — ZERO ``h512_inplace`` shim!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._ext import prepare as prepare_bvt_v3_extension, run_bvt_v3_moe_forward
from ._weights import BVTv3MoEWeights, align_up, record_numeric_tensor

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

try:
    from ignition.preparation.scratch import ScratchArena as _IgnitionScratchArena
except ImportError:  # pragma: no cover
    _IgnitionScratchArena = None  # type: ignore[assignment]


def _is_scratch_arena(obj: Any) -> bool:
    if obj is None:
        return False
    if _IgnitionScratchArena is not None and isinstance(obj, _IgnitionScratchArena):
        return True
    return (
        callable(getattr(obj, "reserve", None))
        and callable(getattr(obj, "register_finalizer", None))
        and callable(getattr(obj, "views", None))
    )


@dataclass(frozen=True)
class BVTv3ScratchBudget:
    tokens: int
    top_k: int
    num_experts: int
    hidden_in: int
    intermediate: int
    total_bytes: int


def bvt_v3_required_scratch_bytes(
    *,
    tokens: int,
    top_k: int,
    num_experts: int,
    hidden_in: int,
    intermediate: int,
) -> BVTv3ScratchBudget:
    """Exact 256-byte-aligned scratch budget matching ``bvt_v3_scratch_bytes`` in ``bvt_v3_kernels.cu`` byte-for-byte.

    Uses a tight intermediate union (`d_act_raw` FP16 for regime 0 `R<=64` aliases `(d_ia, d_isf)` MXFP8
    for regimes 1/2), eliminating unused `d_fc1_bf` bloat (-280 MiB on Flash M=4096, -108 MiB on DS41 M=8192).
    """
    m = int(tokens)
    k = int(top_k)
    e = int(num_experts)
    h = int(hidden_in)
    inter = int(intermediate)
    r = m * k
    max_tiles = e + r
    r_dec = min(r, 64)
    mid_mxfp8 = align_up(r * inter, 256) + align_up(r * (inter >> 5), 256)
    mid_dec_f16 = align_up(r_dec * inter * 2, 256)
    mid_union = max(mid_mxfp8, mid_dec_f16)
    off = 0
    off += align_up(m * h, 256)             # d_pa
    off += align_up(m * (h >> 5), 256)      # d_sf
    off += mid_union                        # union(d_act_raw[R<=64], d_ia + d_isf)
    off += align_up(r * h * 2, 256)         # d_rt_tmp
    off += align_up((e + 1) * 4 * 4, 256)   # d_ecnt, d_eoff, d_ecur
    off += align_up(r * 2 * 4, 256)         # d_stok, d_srt
    off += align_up(max_tiles * 3 * 4, 256) # d_teid, d_toff, d_tcnt
    off += align_up(16 * 4, 256)            # d_meta
    return BVTv3ScratchBudget(
        tokens=m,
        top_k=k,
        num_experts=e,
        hidden_in=h,
        intermediate=inter,
        total_bytes=off,
    )


@dataclass(frozen=True)
class _BVTv3MemoryRequirements:
    scratch_nbytes: int


@dataclass(frozen=True)
class _BVTv3Plan:
    scratch_nbytes: int

    def memory_requirements(self) -> _BVTv3MemoryRequirements:
        return _BVTv3MemoryRequirements(scratch_nbytes=self.scratch_nbytes)


class PreparedBVTv3MoE:
    """Prepared stock-Flare routed MoE layer backed by Blackwell SM120a/SM121a BVT v3.1 kernels."""

    def __init__(
        self,
        source: Any,
        weights: BVTv3MoEWeights,
        route_ids: Any,
        route_weights: Any,
        output: Any,
        *,
        session: Any = None,
        name: str = "bvt_v3_moe",
        workspace: Any = None,
        kernel_cache: Any = None,
        per_route_out: bool = False,
        route_out_fp16: bool = True,
        enable_pdl: bool = True,
        **_ignored: Any,
    ) -> None:
        if not isinstance(weights, BVTv3MoEWeights):
            raise TypeError(f"PreparedBVTv3MoE requires BVTv3MoEWeights, got {type(weights).__name__}")
        src_shape = tuple(int(d) for d in source.shape)
        out_shape = tuple(int(d) for d in output.shape)
        ids_shape = tuple(int(d) for d in route_ids.shape)
        if len(src_shape) != 2 or src_shape[1] != weights.hidden_in:
            raise ValueError(f"PreparedBVTv3MoE expects source [M, {weights.hidden_in}], got {src_shape}")
        m_tok, top_k = src_shape[0], ids_shape[1]
        expected_out = (m_tok, top_k, weights.hidden_in) if per_route_out else (m_tok, weights.hidden_in)
        if out_shape != expected_out:
            raise ValueError(f"output shape {out_shape} != expected {expected_out} (per_route_out={per_route_out})")

        self._is_cuda = bool(_HAS_TORCH and isinstance(source, torch.Tensor) and source.is_cuda)
        if self._is_cuda:
            if source.dtype != torch.bfloat16:
                raise ValueError(f"CUDA PreparedBVTv3MoE expects BF16 source, got {source.dtype}")
            if per_route_out:
                want_dt = torch.float16 if route_out_fp16 else torch.float32
                if output.dtype != want_dt:
                    raise ValueError(f"per_route_out=True route_out_fp16={route_out_fp16} expects {want_dt}, got {output.dtype}")
            elif output.dtype != torch.bfloat16:
                raise ValueError(f"Standalone PreparedBVTv3MoE expects BF16 output, got {output.dtype}")
            prepare_bvt_v3_extension(kernel_cache)

        self.name = str(name)
        self.session = session
        self.source = source
        self.weights = weights
        self.route_ids = route_ids
        self.route_weights = route_weights
        self.output = output
        self.tokens = m_tok
        self.top_k = top_k
        self.per_route_out = bool(per_route_out)
        self.route_out_fp16 = bool(route_out_fp16)
        self.enable_pdl = bool(enable_pdl)
        self._functional = False

        self.budget = bvt_v3_required_scratch_bytes(
            tokens=m_tok,
            top_k=top_k,
            num_experts=weights.num_experts,
            hidden_in=weights.hidden_in,
            intermediate=weights.intermediate,
        )
        self._req_bytes = self.budget.total_bytes
        self.plan = _BVTv3Plan(scratch_nbytes=self._req_bytes)

        self._w1_codes_ptr, self._w2_codes_ptr = weights.uniform_code_views()

        self._workspace_arena = None
        self._scratch: Any = None
        self._bound_scratch = False
        self._owns_scratch = False
        if _is_scratch_arena(workspace):
            self._workspace_arena = workspace
            workspace.reserve(self._req_bytes)

            def _bind() -> None:
                (buf,) = workspace.views(((self._req_bytes,), torch.uint8 if _HAS_TORCH else np.uint8))
                self._scratch = buf
                self._bound_scratch = True

            workspace.register_finalizer(_bind)
        elif workspace is not None and hasattr(workspace, "numel"):
            nbytes = int(workspace.numel() * workspace.element_size())
            if nbytes < self._req_bytes:
                raise ValueError(f"Provided workspace {nbytes} B < required {self._req_bytes} B")
            self._scratch = workspace.view(torch.uint8).narrow(0, 0, self._req_bytes)
            self._bound_scratch = True
        else:
            if _HAS_TORCH and isinstance(source, torch.Tensor):
                self._scratch = torch.empty((self._req_bytes,), dtype=torch.uint8, device=source.device)
            else:
                self._scratch = np.zeros((self._req_bytes,), dtype=np.uint8)
            record_numeric_tensor(self._scratch)
            self._bound_scratch = True
            self._owns_scratch = True

    def disposable_tensors(self) -> tuple[Any, ...]:
        if self._functional:
            return ()
        if self._owns_scratch and self._scratch is not None:
            return (self._scratch,)
        if self._workspace_arena is not None and hasattr(self._workspace_arena, "disposable_tensors"):
            return tuple(self._workspace_arena.disposable_tensors())
        return ()

    def functional(self, *, session: Any = None) -> "PreparedBVTv3MoE":
        self.session = session
        self._functional = True
        self._scratch = None
        self._bound_scratch = False
        return self

    def _resolve_scratch(self, x: Any, explicit_scratch: Any = None) -> Any:
        if explicit_scratch is not None:
            return explicit_scratch
        if self._functional:
            if _HAS_TORCH and isinstance(x, torch.Tensor):
                return torch.empty((self._req_bytes,), dtype=torch.uint8, device=x.device)
            return np.zeros((self._req_bytes,), dtype=np.uint8)
        if self._bound_scratch and self._scratch is not None:
            return self._scratch
        if self._workspace_arena is not None and getattr(self._workspace_arena, "tensor", None) is not None:
            t = self._workspace_arena.tensor
            return t.narrow(0, 0, self._req_bytes) if (_HAS_TORCH and isinstance(t, torch.Tensor)) else t[: self._req_bytes]
        raise RuntimeError("PreparedBVTv3MoE scratch arena was not finalized before forward")

    def run_per_route_into(
        self,
        source: Any,
        route_ids: Any,
        route_weights: Any,
        routes_out: Any,
        *,
        scratch: Any = None,
        route_out_fp16: bool | None = None,
    ) -> Any:
        """Native Stage-2 entry for ``PreparedDS41CustomMoELayerMegakernel`` (``fp16_route_output=True``!).

        Writes unweighted ``[M, top_k, H]`` FP16 (or FP32) routes directly in H512-rotated space
        (when ``weights.w2_output_h512_fused=True``) — ZERO ``h512_inplace`` kernel shim!
        """
        eff_fp16 = (routes_out.dtype == torch.float16) if route_out_fp16 is None else bool(route_out_fp16)
        x_c = source if source.is_contiguous() else source.contiguous()
        ids_i32 = route_ids if (route_ids.dtype == torch.int32 and route_ids.is_contiguous()) else route_ids.to(torch.int32).contiguous()
        rw_f32 = route_weights if (route_weights.dtype == torch.float32 and route_weights.is_contiguous()) else route_weights.to(torch.float32).contiguous()
        scr = self._resolve_scratch(x_c, explicit_scratch=scratch)
        w = self.weights
        run_bvt_v3_moe_forward(
            x=x_c,
            topk_ids=ids_i32,
            topk_weights=rw_f32,
            w1_codes=self._w1_codes_ptr,
            w1_offsets=w.w1_expert_offsets,
            w1_rates=w.w1_expert_rates,
            w1_scales=w.w1_row_scales,
            w2_codes=self._w2_codes_ptr,
            w2_offsets=w.w2_expert_offsets,
            w2_rates=w.w2_expert_rates,
            w2_scales=w.w2_row_scales,
            output=routes_out,
            scratch=scr,
            act_type=w.act_type,
            hidden_in=w.hidden_in,
            intermediate=w.intermediate,
            apply_h128_in=w.apply_h128_in,
            apply_h128_mid=w.apply_h128_mid,
            per_route_out=True,
            route_out_fp16=eff_fp16,
            enable_pdl=self.enable_pdl,
        )
        return routes_out

    def __call__(
        self,
        source: Any = None,
        route_ids: Any = None,
        route_weights: Any = None,
        *,
        output: Any = None,
        scratch: Any = None,
        **_ignored: Any,
    ) -> Any:
        x = self.source if source is None else source
        ids = self.route_ids if route_ids is None else route_ids
        rw = self.route_weights if route_weights is None else route_weights

        if output is not None:
            out = output
        elif self._functional:
            out_shape = (int(x.shape[0]), int(ids.shape[1]), self.weights.hidden_in) if self.per_route_out else tuple(x.shape)
            out_dt = (torch.float16 if self.route_out_fp16 else torch.float32) if self.per_route_out else x.dtype
            out = torch.empty(out_shape, dtype=out_dt, device=x.device)
        else:
            out = self.output

        x_c = x if x.is_contiguous() else x.contiguous()
        ids_i32 = ids if (ids.dtype == torch.int32 and ids.is_contiguous()) else ids.to(torch.int32).contiguous()
        rw_f32 = rw if (rw.dtype == torch.float32 and rw.is_contiguous()) else rw.to(torch.float32).contiguous()
        scr = self._resolve_scratch(x_c, explicit_scratch=scratch)
        w = self.weights
        run_bvt_v3_moe_forward(
            x=x_c,
            topk_ids=ids_i32,
            topk_weights=rw_f32,
            w1_codes=self._w1_codes_ptr,
            w1_offsets=w.w1_expert_offsets,
            w1_rates=w.w1_expert_rates,
            w1_scales=w.w1_row_scales,
            w2_codes=self._w2_codes_ptr,
            w2_offsets=w.w2_expert_offsets,
            w2_rates=w.w2_expert_rates,
            w2_scales=w.w2_row_scales,
            output=out,
            scratch=scr,
            act_type=w.act_type,
            hidden_in=w.hidden_in,
            intermediate=w.intermediate,
            apply_h128_in=w.apply_h128_in,
            apply_h128_mid=w.apply_h128_mid,
            per_route_out=self.per_route_out,
            route_out_fp16=self.route_out_fp16 if self.per_route_out else False,
            enable_pdl=self.enable_pdl,
        )
        if w.w2_output_h512_fused and not self.per_route_out:
            # Un-rotate pre-fused W2_rot = H512 @ W2 back to model space on standalone/prefill path (H512 @ H512 = I)
            _apply_fwht512_inplace(out)
        return out


def _apply_fwht512_inplace(x: "torch.Tensor") -> None:
    orig = x.shape
    d = int(orig[-1])
    y = x.to(torch.float32).reshape(-1, d // 512, 512)
    for step in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        y = y.reshape(-1, 512 // (2 * step), 2, step)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2)
    x.copy_((y.reshape(orig) * (1.0 / (512.0 ** 0.5))).to(x.dtype))
