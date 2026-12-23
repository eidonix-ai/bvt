# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native ``b12x`` CuTe DSL 3-stage persistent full-layer megakernel for DS41 BVT v3.1 MoE.

Plugs ``PreparedBVTv3MoE`` (``BVTv3MoEWeights`` with ``w2_output_h512_fused=True``) directly
into unmodified stock ``b12x.moe.persistent.launch_trellismx_{pre,post}_ffn`` with:
  - **ZERO ``b12x`` edits** and **ZERO Rust edits** (``M = 1..96``, ``TP = 1/2/3/4``, SM120 PDL)
  - **Native ``fp16_route_output=True``** (FP16 ``[M, 6, 5120]`` Stage-2 routes -> 2x lower Stage-2->3
    DRAM/L2 traffic than FP32 routes!)
  - **ZERO ``h512_inplace`` kernel shim** (``W2_rot = H512 @ W2`` is pre-fused offline in the
    BVT v3.1 encoder and cancelled bit-accurately by stock Stage-3 ``TrellisMXPostFFNMegakernel``!)
  - Explicit Inductor-managed ``bvt_scratch`` in ``mutates_args`` + exact 3-tuple ``out_qkv_bases``
    (``a_values, a_scales, a_scales_mma``) + ``dense_encoded_layout`` support in ``run_post_norm``.
"""

from __future__ import annotations

import itertools
import weakref

import torch

from hyperflare_recipes.components.ds41_mxfp4_megakernel import (
    _as_uint8_view_if_e8m0,
    _extract_wo_parts,
    _fallback_oa_for_intermediate,
    _reject,
)
from hyperflare_recipes.components.ds41_trellismx_megakernel import (
    TRELLISMX_LAYER_HIDDEN,
    TRELLISMX_LAYER_MAX_ROWS,
    TRELLISMX_LAYER_SUPPORTED_INTERS,
    TRELLISMX_LAYER_SUPPORTED_WORLD_SIZES,
    _resolve_trellismx_regime,
    _shared_trellismx_workspace,
    compile_trellismx_post_ffn,
    compile_trellismx_pre_ffn,
    default_trellismx_oa_for_intermediate,
    has_trellismx_persistent_layer,
    launch_trellismx_post_ffn,
    launch_trellismx_pre_ffn,
    pack_peer_ptrs_tensor,
)
from ignition.preparation.persistent import persistent_zeros
from ignition.preparation.tensor_metadata import record_numeric_tensor

_HANDLES = itertools.count(1)
_OWNERS: weakref.WeakValueDictionary[int, object] = weakref.WeakValueDictionary()


def _is_bvt_v3_h512_weights(routed) -> bool:
    if routed is None:
        return False
    if type(routed).__name__ != "BVTv3MoEWeights":
        return False
    return bool(getattr(routed, "w2_output_h512_fused", False))


def _shared_unit_suh(device: torch.device, session) -> torch.Tensor:
    if session is None:
        t = persistent_zeros((TRELLISMX_LAYER_HIDDEN,), dtype=torch.float16, device=device)
        t.fill_(1.0)
        record_numeric_tensor(t)
        return t
    cache = getattr(session, "_ds41_bvt_v3_unit_suh", None)
    if cache is None:
        cache = {}
        session._ds41_bvt_v3_unit_suh = cache
    key = int(device.index or 0)
    t = cache.get(key)
    if t is None:
        t = persistent_zeros((TRELLISMX_LAYER_HIDDEN,), dtype=torch.float16, device=device)
        t.fill_(1.0)
        record_numeric_tensor(t)
        cache[key] = t
    return t


@torch.library.custom_op(
    "flare::ds41_bvt_v3_layer_megakernel",
    mutates_args=(
        "workspace",
        "bvt_scratch",
        "dummy_packed_a",
        "dummy_scale_flat",
        "routes_f16",
        "topk_ids",
        "topk_weights",
        "shared_out",
        "y_norm_buf",
        "combined_out",
        "resid1",
        "ffn_pre",
        "ffn_post",
        "ffn_comb",
    ),
)
def _run_ds41_bvt_v3_layer_megakernel(
    o_attn: torch.Tensor,
    cos_sin: torch.Tensor,
    wo_a_vals: torch.Tensor,
    wo_a_scale_mma: torch.Tensor,
    wo_b_vals: torch.Tensor,
    wo_b_scale_mma: torch.Tensor,
    resid0: torch.Tensor,
    attn_post: torch.Tensor,
    attn_comb: torch.Tensor,
    attn_pre: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    ffn_norm: torch.Tensor,
    w_router: torch.Tensor,
    correction_bias: torch.Tensor,
    vision_correction_bias: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    positions: torch.Tensor | None,
    sh_gu_vals: torch.Tensor,
    sh_gu_scale_mma: torch.Tensor,
    sh_dn_vals: torch.Tensor,
    sh_dn_scale_mma: torch.Tensor,
    workspace: torch.Tensor,
    bvt_scratch: torch.Tensor,
    dummy_packed_a: torch.Tensor,
    dummy_scale_flat: torch.Tensor,
    routes_f16: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    shared_out: torch.Tensor,
    y_norm_buf: torch.Tensor,
    combined_out: torch.Tensor,
    resid1: torch.Tensor,
    ffn_pre: torch.Tensor,
    ffn_post: torch.Tensor,
    ffn_comb: torch.Tensor,
    handle: int,
) -> None:
    owner: PreparedDS41CustomMoELayerMegakernel = _OWNERS[handle]  # type: ignore[assignment]
    owner._launch_3stage(
        o_attn=o_attn, cos_sin=cos_sin,
        wo_a_vals=wo_a_vals, wo_a_scale_mma=wo_a_scale_mma,
        wo_b_vals=wo_b_vals, wo_b_scale_mma=wo_b_scale_mma,
        resid0=resid0, attn_post=attn_post, attn_comb=attn_comb, attn_pre=attn_pre,
        fn=fn, hc_scale=hc_scale, hc_base=hc_base, ffn_norm=ffn_norm,
        w_router=w_router, correction_bias=correction_bias,
        vision_correction_bias=vision_correction_bias, image_mask=image_mask,
        num_valid_tokens=num_valid_tokens, positions=positions,
        sh_gu_vals=sh_gu_vals, sh_gu_scale_mma=sh_gu_scale_mma,
        sh_dn_vals=sh_dn_vals, sh_dn_scale_mma=sh_dn_scale_mma,
        workspace=workspace, bvt_scratch=bvt_scratch,
        dummy_packed_a=dummy_packed_a, dummy_scale_flat=dummy_scale_flat,
        routes_f16=routes_f16, topk_ids=topk_ids, topk_weights=topk_weights,
        shared_out=shared_out, y_norm_buf=y_norm_buf,
        combined_out=combined_out, resid1=resid1,
        ffn_pre=ffn_pre, ffn_post=ffn_post, ffn_comb=ffn_comb,
    )


@_run_ds41_bvt_v3_layer_megakernel.register_fake
def _fake_ds41_bvt_v3_layer_megakernel(*args):
    del args


@torch.library.custom_op(
    "flare::ds41_bvt_v3_layer_post_norm",
    mutates_args=(
        "workspace",
        "bvt_scratch",
        "dummy_packed_a",
        "dummy_scale_flat",
        "routes_f16",
        "topk_ids",
        "topk_weights",
        "shared_out",
        "y_norm_buf",
        "combined_out",
        "resid1",
        "ffn_pre",
        "ffn_post",
        "ffn_comb",
        "pm_next_resid",
        "pm_next_norm_out",
    ),
)
def _run_ds41_bvt_v3_layer_post_norm(
    o_attn: torch.Tensor,
    cos_sin: torch.Tensor,
    wo_a_vals: torch.Tensor,
    wo_a_scale_mma: torch.Tensor,
    wo_b_vals: torch.Tensor,
    wo_b_scale_mma: torch.Tensor,
    resid0: torch.Tensor,
    attn_post: torch.Tensor,
    attn_comb: torch.Tensor,
    attn_pre: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    ffn_norm: torch.Tensor,
    w_router: torch.Tensor,
    correction_bias: torch.Tensor,
    vision_correction_bias: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    positions: torch.Tensor | None,
    sh_gu_vals: torch.Tensor,
    sh_gu_scale_mma: torch.Tensor,
    sh_dn_vals: torch.Tensor,
    sh_dn_scale_mma: torch.Tensor,
    workspace: torch.Tensor,
    bvt_scratch: torch.Tensor,
    dummy_packed_a: torch.Tensor,
    dummy_scale_flat: torch.Tensor,
    routes_f16: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    shared_out: torch.Tensor,
    y_norm_buf: torch.Tensor,
    pm_next_norm: torch.Tensor,
    combined_out: torch.Tensor,
    resid1: torch.Tensor,
    ffn_pre: torch.Tensor,
    ffn_post: torch.Tensor,
    ffn_comb: torch.Tensor,
    pm_next_resid: torch.Tensor,
    pm_next_norm_out: torch.Tensor,
    pm_norm_eps: float,
    pm_min_amax: float,
    handle: int,
) -> None:
    owner: PreparedDS41CustomMoELayerMegakernel = _OWNERS[handle]  # type: ignore[assignment]
    owner._launch_3stage(
        o_attn=o_attn, cos_sin=cos_sin,
        wo_a_vals=wo_a_vals, wo_a_scale_mma=wo_a_scale_mma,
        wo_b_vals=wo_b_vals, wo_b_scale_mma=wo_b_scale_mma,
        resid0=resid0, attn_post=attn_post, attn_comb=attn_comb, attn_pre=attn_pre,
        fn=fn, hc_scale=hc_scale, hc_base=hc_base, ffn_norm=ffn_norm,
        w_router=w_router, correction_bias=correction_bias,
        vision_correction_bias=vision_correction_bias, image_mask=image_mask,
        num_valid_tokens=num_valid_tokens, positions=positions,
        sh_gu_vals=sh_gu_vals, sh_gu_scale_mma=sh_gu_scale_mma,
        sh_dn_vals=sh_dn_vals, sh_dn_scale_mma=sh_dn_scale_mma,
        workspace=workspace, bvt_scratch=bvt_scratch,
        dummy_packed_a=dummy_packed_a, dummy_scale_flat=dummy_scale_flat,
        routes_f16=routes_f16, topk_ids=topk_ids, topk_weights=topk_weights,
        shared_out=shared_out, y_norm_buf=y_norm_buf,
        pm_next_norm=pm_next_norm, combined_out=combined_out, resid1=resid1,
        ffn_pre=ffn_pre, ffn_post=ffn_post, ffn_comb=ffn_comb,
        pm_next_resid=pm_next_resid, pm_next_norm_out=pm_next_norm_out,
        pm_next_a_vals=None, pm_next_a_smma=None,
        pm_norm_eps=pm_norm_eps, pm_min_amax=pm_min_amax,
    )


@_run_ds41_bvt_v3_layer_post_norm.register_fake
def _fake_ds41_bvt_v3_layer_post_norm(*args):
    del args


@torch.library.custom_op(
    "flare::ds41_bvt_v3_layer_post_norm_mxfp8",
    mutates_args=(
        "workspace",
        "bvt_scratch",
        "dummy_packed_a",
        "dummy_scale_flat",
        "routes_f16",
        "topk_ids",
        "topk_weights",
        "shared_out",
        "y_norm_buf",
        "combined_out",
        "resid1",
        "ffn_pre",
        "ffn_post",
        "ffn_comb",
        "pm_next_resid",
        "pm_next_norm_out",
        "pm_next_a_vals",
        "pm_next_a_smma",
    ),
)
def _run_ds41_bvt_v3_layer_post_norm_mxfp8(
    o_attn: torch.Tensor,
    cos_sin: torch.Tensor,
    wo_a_vals: torch.Tensor,
    wo_a_scale_mma: torch.Tensor,
    wo_b_vals: torch.Tensor,
    wo_b_scale_mma: torch.Tensor,
    resid0: torch.Tensor,
    attn_post: torch.Tensor,
    attn_comb: torch.Tensor,
    attn_pre: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    ffn_norm: torch.Tensor,
    w_router: torch.Tensor,
    correction_bias: torch.Tensor,
    vision_correction_bias: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    positions: torch.Tensor | None,
    sh_gu_vals: torch.Tensor,
    sh_gu_scale_mma: torch.Tensor,
    sh_dn_vals: torch.Tensor,
    sh_dn_scale_mma: torch.Tensor,
    workspace: torch.Tensor,
    bvt_scratch: torch.Tensor,
    dummy_packed_a: torch.Tensor,
    dummy_scale_flat: torch.Tensor,
    routes_f16: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    shared_out: torch.Tensor,
    y_norm_buf: torch.Tensor,
    pm_next_norm: torch.Tensor,
    combined_out: torch.Tensor,
    resid1: torch.Tensor,
    ffn_pre: torch.Tensor,
    ffn_post: torch.Tensor,
    ffn_comb: torch.Tensor,
    pm_next_resid: torch.Tensor,
    pm_next_norm_out: torch.Tensor,
    pm_next_a_vals: torch.Tensor,
    pm_next_a_smma: torch.Tensor,
    pm_norm_eps: float,
    pm_min_amax: float,
    handle: int,
) -> None:
    owner: PreparedDS41CustomMoELayerMegakernel = _OWNERS[handle]  # type: ignore[assignment]
    owner._launch_3stage(
        o_attn=o_attn, cos_sin=cos_sin,
        wo_a_vals=wo_a_vals, wo_a_scale_mma=wo_a_scale_mma,
        wo_b_vals=wo_b_vals, wo_b_scale_mma=wo_b_scale_mma,
        resid0=resid0, attn_post=attn_post, attn_comb=attn_comb, attn_pre=attn_pre,
        fn=fn, hc_scale=hc_scale, hc_base=hc_base, ffn_norm=ffn_norm,
        w_router=w_router, correction_bias=correction_bias,
        vision_correction_bias=vision_correction_bias, image_mask=image_mask,
        num_valid_tokens=num_valid_tokens, positions=positions,
        sh_gu_vals=sh_gu_vals, sh_gu_scale_mma=sh_gu_scale_mma,
        sh_dn_vals=sh_dn_vals, sh_dn_scale_mma=sh_dn_scale_mma,
        workspace=workspace, bvt_scratch=bvt_scratch,
        dummy_packed_a=dummy_packed_a, dummy_scale_flat=dummy_scale_flat,
        routes_f16=routes_f16, topk_ids=topk_ids, topk_weights=topk_weights,
        shared_out=shared_out, y_norm_buf=y_norm_buf,
        pm_next_norm=pm_next_norm, combined_out=combined_out, resid1=resid1,
        ffn_pre=ffn_pre, ffn_post=ffn_post, ffn_comb=ffn_comb,
        pm_next_resid=pm_next_resid, pm_next_norm_out=pm_next_norm_out,
        pm_next_a_vals=pm_next_a_vals, pm_next_a_smma=pm_next_a_smma,
        pm_norm_eps=pm_norm_eps, pm_min_amax=pm_min_amax,
    )


@_run_ds41_bvt_v3_layer_post_norm_mxfp8.register_fake
def _fake_ds41_bvt_v3_layer_post_norm_mxfp8(*args):
    del args


class PreparedDS41CustomMoELayerMegakernel:
    """3-stage PDL persistent full-layer megakernel for DS41 BVT v3.1 (native FP16 Stage-2, 0 h512_inplace)."""

    @staticmethod
    def fits(
        source: torch.Tensor,
        layer_weights,
        *,
        top_k: int,
        score_func: str,
        renormalize: bool,
        swiglu_limit: float | None,
        world_size: int = 1,
        allreduce_peer_ptrs=None,
        enabled: bool = True,
        max_rows: int = TRELLISMX_LAYER_MAX_ROWS,
    ) -> bool:
        if not enabled or not has_trellismx_persistent_layer():
            return False
        if (
            source.device.type != "cuda"
            or source.ndim != 2
            or source.dtype != torch.bfloat16
            or not source.is_contiguous()
        ):
            return False
        tokens, hidden = int(source.shape[0]), int(source.shape[1])
        row_limit = min(int(max_rows), TRELLISMX_LAYER_MAX_ROWS)
        if not (1 <= tokens <= row_limit):
            return False
        tag = "DS41-BVT-V3-MEGA"
        if int(world_size) not in TRELLISMX_LAYER_SUPPORTED_WORLD_SIZES:
            return _reject(source.device, tokens, f"unsupported world_size={world_size}", tag=tag)
        if int(world_size) > 1 and allreduce_peer_ptrs is None:
            return _reject(source.device, tokens, "missing push_v2 allreduce_peer_ptrs", tag=tag)
        cap = torch.cuda.get_device_capability(source.device)
        if cap != (12, 0):
            return _reject(source.device, tokens, f"cap={cap}", tag=tag)
        if hidden != TRELLISMX_LAYER_HIDDEN:
            return _reject(source.device, tokens, f"hidden={hidden}", tag=tag)
        if score_func not in ("sqrtsoftplus", "sigmoid") or not renormalize or swiglu_limit is None:
            return _reject(source.device, tokens, f"score_func={score_func!r}", tag=tag)

        expert_weights = getattr(layer_weights, "experts", None)
        if expert_weights is None or getattr(expert_weights, "hot_map", None) is not None:
            return False
        routed = getattr(expert_weights, "experts", None)
        if not _is_bvt_v3_h512_weights(routed):
            return False
        if (
            int(routed.hidden_in) != TRELLISMX_LAYER_HIDDEN
            or (int(routed.num_experts), int(top_k)) != (384, 6)
            or int(routed.intermediate) not in TRELLISMX_LAYER_SUPPORTED_INTERS
        ):
            return _reject(source.device, tokens, "BVTv3 geometry mismatch", tag=tag)
        attn_w = getattr(layer_weights, "attention", None)
        if not isinstance(attn_w, dict) or "output" not in attn_w:
            return _reject(source.device, tokens, "missing attention['output']", tag=tag)
        if _extract_wo_parts(attn_w["output"]) is None:
            return _reject(source.device, tokens, "attention['output'] is not packed MXFP8 wo_a/wo_b", tag=tag)
        sh = getattr(expert_weights, "shared", None)
        if sh is None or getattr(sh, "gate_up", None) is None or getattr(sh, "down", None) is None:
            return _reject(source.device, tokens, "missing shared expert", tag=tag)
        res_w = getattr(layer_weights, "residual", None)
        if not isinstance(res_w, dict) or "hc_ffn_fn" not in res_w:
            return _reject(source.device, tokens, "missing residual hc_ffn weights", tag=tag)
        return True

    def __init__(
        self,
        source: torch.Tensor,
        layer_weights,
        *,
        routed_experts,
        session=None,
        top_k: int = 6,
        routed_scaling_factor: float = 1.5,
        swiglu_limit: float = 10.0,
        has_image_mask: bool = False,
        has_valid_tokens: bool = False,
        rank: int = 0,
        world_size: int = 1,
        allreduce_peer_ptrs=None,
        norm_eps: float = 1e-20,
        hc_eps: float = 1e-6,
        score_func: str = "sqrtsoftplus",
        use_pdl: bool = True,
    ) -> None:
        self.device = source.device
        self.tokens = int(source.shape[0])
        self.hidden = int(source.shape[1])
        self.top_k = int(top_k)
        self.experts = int(routed_experts.weights.num_experts)
        self.intermediate = int(routed_experts.weights.intermediate)
        self.routed_experts = routed_experts
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.swiglu_limit = float(swiglu_limit)
        self.has_image_mask = bool(has_image_mask)
        self.has_valid_tokens = bool(has_valid_tokens)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.norm_eps = float(norm_eps)
        self.hc_eps = float(hc_eps)
        self.score_func = str(score_func)
        self.use_pdl = bool(use_pdl)
        self.max_rows = _resolve_trellismx_regime(self.tokens)
        self.oa = default_trellismx_oa_for_intermediate(self.intermediate)
        if self.oa is None:
            self.oa = _fallback_oa_for_intermediate(self.intermediate)
        self.cps = 2
        self.allreduce_peer_ptrs = (
            pack_peer_ptrs_tensor(allreduce_peer_ptrs, device=self.device)
            if (allreduce_peer_ptrs is not None and self.world_size > 1 and not isinstance(allreduce_peer_ptrs, torch.Tensor))
            else (allreduce_peer_ptrs if self.world_size > 1 else None)
        )

        wo_parts = _extract_wo_parts(layer_weights.attention["output"])
        assert wo_parts is not None
        self.wo_a_vals, self.wo_a_scale_mma, self.wo_b_vals, self.wo_b_scale_mma, self.oa = wo_parts

        res_w = layer_weights.residual
        self.fn = res_w["hc_ffn_fn"]
        self.hc_scale = res_w["hc_ffn_scale"]
        self.hc_base = res_w["hc_ffn_base"]
        self.ffn_norm = res_w["ffn_norm.weight"]
        self.w_router = layer_weights.experts.router
        self.correction_bias = layer_weights.experts.correction
        self.vision_correction_bias = getattr(layer_weights.experts, "vision_correction", None) if self.has_image_mask else None

        sh = layer_weights.experts.shared
        self.sh_gu_vals = sh.gate_up.weight.values
        self.sh_gu_scale_mma = _as_uint8_view_if_e8m0(sh.gate_up.weight.scale_mma)
        self.sh_dn_vals = sh.down.weight.values
        self.sh_dn_scale_mma = _as_uint8_view_if_e8m0(sh.down.weight.scale_mma)
        if self.rank == 0 and self.tokens in (1, 4, 8, 16, 64):
            print(f"[DS41-BVT-V3-MEGA] Activated native FP16 3-stage megakernel: M={self.tokens} (regime={self.max_rows}) oa={self.oa} TP={self.world_size}", flush=True)

        for _t in (
            self.wo_a_vals, self.wo_a_scale_mma, self.wo_b_vals, self.wo_b_scale_mma,
            self.fn, self.hc_scale, self.hc_base, self.ffn_norm,
            self.w_router, self.correction_bias, self.vision_correction_bias,
            self.sh_gu_vals, self.sh_gu_scale_mma, self.sh_dn_vals, self.sh_dn_scale_mma,
        ):
            if _t is not None:
                record_numeric_tensor(_t)
        self._unit_suh = _shared_unit_suh(self.device, session)
        self.workspace = _shared_trellismx_workspace(
            self.device, session, self.intermediate, self.max_rows, self.oa
        )
        self._compiled_pre = None
        self._compiled_post = None
        self.fuse_post_mhc_enabled = False
        self._compiled_fuse_post_mhc = False
        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self
        if session is not None:
            from ignition.preparation.tuning import register_finalizer
            register_finalizer(session, self._finalize)

    def _inbox_max_rows(self) -> int:
        return TRELLISMX_LAYER_MAX_ROWS if self.world_size > 1 else self.max_rows

    def fuse_post_mhc(self, *, next_norm: torch.Tensor | None = None, next_mxfp8: bool = False) -> None:
        del next_norm, next_mxfp8
        self.fuse_post_mhc_enabled = True
        self._compiled_fuse_post_mhc = True

    def functional(self, *, session=None):
        del session
        return self

    def _finalize(self) -> None:
        from b12x.preparation import load_programs
        compiled_pre = compile_trellismx_pre_ffn(
            mode="full_tail",
            num_experts=self.experts,
            top_k=self.top_k,
            hidden=self.hidden,
            intermediate=self.intermediate,
            oa=self.oa,
            max_rows=self.max_rows,
            ctas_per_sm=self.cps,
            use_pdl=self.use_pdl,
            score_func=self.score_func,
            world_size=self.world_size,
            p8_input_mode="1plane",
            inbox_max_rows=self._inbox_max_rows(),
            device=int(self.device.index or 0),
        )
        compiled_post = compile_trellismx_post_ffn(
            num_experts=self.experts,
            top_k=self.top_k,
            hidden=self.hidden,
            max_rows=self.max_rows,
            ctas_per_sm=self.cps,
            use_pdl=self.use_pdl,
            world_size=self.world_size,
            fp16_route_output=False,
            has_shared_out=True,
            fuse_post_mhc=bool(self.fuse_post_mhc_enabled),
            inbox_max_rows=self._inbox_max_rows(),
            device=int(self.device.index or 0),
        )
        load_programs(compiled_pre)
        load_programs(compiled_post)
        self._compiled_pre = compiled_pre
        self._compiled_post = compiled_post
        self._compiled_fuse_post_mhc = bool(self.fuse_post_mhc_enabled)

    def _alloc_transient_buffers(self, m: int, dev: torch.device):
        dummy_packed_a = torch.empty((m, self.hidden), dtype=torch.uint8, device=dev)
        dummy_scale_flat = torch.empty((m, self.hidden // 32), dtype=torch.uint8, device=dev)
        routes_f16 = torch.empty((m, self.top_k, self.hidden), dtype=torch.float32, device=dev)
        topk_ids = torch.empty((m, self.top_k), dtype=torch.int32, device=dev)
        topk_weights = torch.empty((m, self.top_k), dtype=torch.float32, device=dev)
        shared_out = torch.empty((m, self.hidden), dtype=torch.bfloat16, device=dev)
        y_norm_buf = torch.empty((m, self.hidden), dtype=torch.bfloat16, device=dev)
        bvt_scratch = torch.empty((self.routed_experts._req_bytes,), dtype=torch.uint8, device=dev)
        return dummy_packed_a, dummy_scale_flat, routes_f16, topk_ids, topk_weights, shared_out, y_norm_buf, bvt_scratch

    def _launch_3stage(self, **kwargs) -> None:
        inbox_max_rows = self._inbox_max_rows()
        # Stage 1: Stock b12x PreFFN (invRoPE + wo_a/b + Push-v2 AR + mHC + RMSNorm + Router + Shared Expert)
        launch_trellismx_pre_ffn(
            o_attn=kwargs["o_attn"],
            cos_sin=kwargs["cos_sin"],
            wo_a_vals=kwargs["wo_a_vals"],
            wo_a_scale_mma=kwargs["wo_a_scale_mma"],
            wo_b_vals=kwargs["wo_b_vals"],
            wo_b_scale_mma=kwargs["wo_b_scale_mma"],
            resid0=kwargs["resid0"],
            attn_post=kwargs["attn_post"],
            attn_comb=kwargs["attn_comb"],
            attn_pre=kwargs["attn_pre"],
            fn=kwargs["fn"],
            hc_scale=kwargs["hc_scale"],
            hc_base=kwargs["hc_base"],
            ffn_norm=kwargs["ffn_norm"],
            resid1=kwargs["resid1"],
            ffn_pre=kwargs["ffn_pre"],
            ffn_post=kwargs["ffn_post"],
            ffn_comb=kwargs["ffn_comb"],
            y_norm_out=kwargs["y_norm_buf"],
            w_router=kwargs["w_router"],
            correction_bias=kwargs["correction_bias"],
            sh_gu_vals=kwargs["sh_gu_vals"],
            sh_gu_scale_mma=kwargs["sh_gu_scale_mma"],
            sh_dn_vals=kwargs["sh_dn_vals"],
            sh_dn_scale_mma=kwargs["sh_dn_scale_mma"],
            gate_up_suh=self._unit_suh,
            p8_packed_a=kwargs["dummy_packed_a"],
            p8_scale_flat=kwargs["dummy_scale_flat"],
            topk_ids_out=kwargs["topk_ids"],
            topk_weights_out=kwargs["topk_weights"],
            shared_out=kwargs["shared_out"],
            ws=kwargs["workspace"],
            vision_correction_bias=kwargs["vision_correction_bias"],
            image_mask=kwargs["image_mask"],
            num_valid_tokens=kwargs["num_valid_tokens"],
            positions=kwargs["positions"],
            mode="full_tail",
            num_experts=self.experts,
            top_k=self.top_k,
            intermediate=self.intermediate,
            oa=self.oa,
            max_rows=self.max_rows,
            ctas_per_sm=self.cps,
            use_pdl=self.use_pdl,
            score_func=self.score_func,
            p8_input_mode="1plane",
            p8_rp2_stride=0,
            routed_scaling_factor=self.routed_scaling_factor,
            swiglu_limit=self.swiglu_limit,
            norm_eps=self.norm_eps,
            hc_eps=self.hc_eps,
            allreduce_peer_ptrs=self.allreduce_peer_ptrs,
            rank=self.rank,
            world_size=self.world_size,
            inbox_max_rows=inbox_max_rows,
            compiled=self._compiled_pre,
        )

        # Stage 2: Native Zero-SMEM BVT v3.1 -> unweighted FP16 [M, 6, 5120] directly in H512 space (ZERO h512_inplace!)
        self.routed_experts.run_per_route_into(
            kwargs["y_norm_buf"],
            kwargs["topk_ids"],
            kwargs["topk_weights"],
            kwargs["routes_f16"],
            scratch=kwargs["bvt_scratch"],
            route_out_fp16=False,
        )

        # Stage 3: Stock b12x PostFFN (fp16_route_output=True -> TopKSum + H512 involution + shared_out + Push-v2 AR + J_PN)
        pm_next_resid = kwargs.get("pm_next_resid")
        pm_next_norm_out = kwargs.get("pm_next_norm_out")
        want_fuse = pm_next_resid is not None or pm_next_norm_out is not None
        compiled_post = (
            self._compiled_post
            if (self._compiled_post is not None and self._compiled_fuse_post_mhc == want_fuse)
            else None
        )
        launch_trellismx_post_ffn(
            routes=kwargs["routes_f16"],
            topk_weights=kwargs["topk_weights"],
            topk_ids=kwargs["topk_ids"],
            ws=kwargs["workspace"],
            combined_out=kwargs["combined_out"],
            down_svh=None,
            shared_out=kwargs["shared_out"],
            num_valid_tokens=kwargs["num_valid_tokens"],
            positions=kwargs["positions"],
            num_experts=self.experts,
            top_k=self.top_k,
            intermediate=self.intermediate,
            oa=self.oa,
            full_tail=True,
            max_rows=self.max_rows,
            ctas_per_sm=self.cps,
            use_pdl=self.use_pdl,
            fp16_route_output=False,
            allreduce_peer_ptrs=self.allreduce_peer_ptrs,
            rank=self.rank,
            world_size=self.world_size,
            inbox_max_rows=inbox_max_rows,
            pm_resid1=kwargs.get("resid1") if want_fuse else None,
            pm_ffn_post=kwargs.get("ffn_post") if want_fuse else None,
            pm_ffn_comb=kwargs.get("ffn_comb") if want_fuse else None,
            pm_ffn_pre=kwargs.get("ffn_pre") if want_fuse else None,
            pm_next_norm=kwargs.get("pm_next_norm"),
            pm_next_resid=pm_next_resid,
            pm_next_norm_out=pm_next_norm_out,
            pm_next_a_vals=kwargs.get("pm_next_a_vals"),
            pm_next_a_smma=kwargs.get("pm_next_a_smma"),
            pm_norm_eps=self.norm_eps if kwargs.get("pm_norm_eps") is None else float(kwargs["pm_norm_eps"]),
            pm_min_amax=float(kwargs.get("pm_min_amax", 0.0)),
            compiled=compiled_post,
        )

    def run_post_norm(
        self,
        attended: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        attn_mix: torch.Tensor,
        positions: torch.Tensor | None,
        next_norm: torch.Tensor,
        *,
        angles: torch.Tensor,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        dense_encoded_layout=None,
        mma_pads=None,
        norm_eps: float | None = None,
        min_amax: float = 0.0,
        out_residual: torch.Tensor | None = None,
        out_normalized: torch.Tensor | None = None,
        out_qkv_bases=None,
        out_pre_mix: torch.Tensor | None = None,
        token_scale=None,
        workspace: torch.Tensor | None = None,
    ):
        _ = workspace
        if token_scale is not None:
            raise ValueError("BVT v3.1 megakernel does not support non-None token_scale")
        o_attn = attended.reshape(attended.shape[0], -1)
        m = int(residual.shape[0])
        dev = residual.device
        dummy_a, dummy_sf, routes_f16, topk_ids, topk_weights, shared_out, y_norm_buf, bvt_scratch = (
            self._alloc_transient_buffers(m, dev)
        )
        combined_out = torch.empty((m, self.hidden), dtype=torch.bfloat16, device=dev)
        resid1 = torch.empty_like(residual)
        ffn_pre = torch.empty((m, 4), dtype=torch.float32, device=dev) if out_pre_mix is None else out_pre_mix
        ffn_post = torch.empty((m, 4), dtype=torch.float32, device=dev)
        ffn_comb = torch.empty((m, 4, 4), dtype=torch.float32, device=dev)
        next_resid = torch.empty_like(residual) if out_residual is None else out_residual
        next_norm_out = (
            torch.empty((m, self.hidden), dtype=torch.bfloat16, device=dev)
            if out_normalized is None
            else out_normalized
        )
        im_u8 = None
        if image_mask is not None and self.has_image_mask:
            im_u8 = (
                image_mask.view(torch.uint8)
                if (image_mask.dtype == torch.bool and image_mask.is_contiguous())
                else image_mask.to(torch.uint8).contiguous()
            )
        eff_eps = self.norm_eps if norm_eps is None else float(norm_eps)
        if out_qkv_bases is not None or dense_encoded_layout is not None:
            if out_qkv_bases is not None:
                a_vals, a_scales, a_smma = out_qkv_bases
            else:
                from hyperflare_recipes.components.mla_norm_quant import dense_bases_with_pads

                a_vals, a_scales, a_smma = dense_bases_with_pads(dense_encoded_layout, dev, mma_pads)
            _run_ds41_bvt_v3_layer_post_norm_mxfp8(
                o_attn, angles, self.wo_a_vals, self.wo_a_scale_mma, self.wo_b_vals, self.wo_b_scale_mma,
                residual, post, comb, attn_mix, self.fn, self.hc_scale, self.hc_base, self.ffn_norm,
                self.w_router, self.correction_bias, self.vision_correction_bias, im_u8,
                num_valid_tokens if self.has_valid_tokens else None, positions,
                self.sh_gu_vals, self.sh_gu_scale_mma, self.sh_dn_vals, self.sh_dn_scale_mma,
                self.workspace, bvt_scratch, dummy_a, dummy_sf, routes_f16, topk_ids, topk_weights,
                shared_out, y_norm_buf, next_norm, combined_out, resid1, ffn_pre, ffn_post, ffn_comb,
                next_resid, next_norm_out, a_vals, a_smma, eff_eps, float(min_amax), self.handle,
            )
            prequant_qkv_bases = (a_vals, a_scales, a_smma)
        else:
            _run_ds41_bvt_v3_layer_post_norm(
                o_attn, angles, self.wo_a_vals, self.wo_a_scale_mma, self.wo_b_vals, self.wo_b_scale_mma,
                residual, post, comb, attn_mix, self.fn, self.hc_scale, self.hc_base, self.ffn_norm,
                self.w_router, self.correction_bias, self.vision_correction_bias, im_u8,
                num_valid_tokens if self.has_valid_tokens else None, positions,
                self.sh_gu_vals, self.sh_gu_scale_mma, self.sh_dn_vals, self.sh_dn_scale_mma,
                self.workspace, bvt_scratch, dummy_a, dummy_sf, routes_f16, topk_ids, topk_weights,
                shared_out, y_norm_buf, next_norm, combined_out, resid1, ffn_pre, ffn_post, ffn_comb,
                next_resid, next_norm_out, eff_eps, float(min_amax), self.handle,
            )
            prequant_qkv_bases = None
        return (next_resid, next_norm_out, prequant_qkv_bases), ffn_pre

    def run_full_layer(
        self,
        attended: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        attn_mix: torch.Tensor,
        positions: torch.Tensor | None,
        *,
        angles: torch.Tensor,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        out=None,
        token_scale=None,
        workspace: torch.Tensor | None = None,
    ):
        _ = workspace
        if token_scale is not None:
            raise ValueError("BVT v3.1 megakernel does not support non-None token_scale")
        o_attn = attended.reshape(attended.shape[0], -1)
        m = int(residual.shape[0])
        dev = residual.device
        dummy_a, dummy_sf, routes_f16, topk_ids, topk_weights, shared_out, y_norm_buf, bvt_scratch = (
            self._alloc_transient_buffers(m, dev)
        )
        if out is not None:
            combined_out, resid1, ffn_post, ffn_comb, ffn_pre = out
        else:
            combined_out = torch.empty((m, self.hidden), dtype=torch.bfloat16, device=dev)
            resid1 = torch.empty_like(residual)
            ffn_pre = torch.empty((m, 4), dtype=torch.float32, device=dev)
            ffn_post = torch.empty((m, 4), dtype=torch.float32, device=dev)
            ffn_comb = torch.empty((m, 4, 4), dtype=torch.float32, device=dev)
        im_u8 = None
        if image_mask is not None and self.has_image_mask:
            im_u8 = (
                image_mask.view(torch.uint8)
                if (image_mask.dtype == torch.bool and image_mask.is_contiguous())
                else image_mask.to(torch.uint8).contiguous()
            )
        _run_ds41_bvt_v3_layer_megakernel(
            o_attn, angles, self.wo_a_vals, self.wo_a_scale_mma, self.wo_b_vals, self.wo_b_scale_mma,
            residual, post, comb, attn_mix, self.fn, self.hc_scale, self.hc_base, self.ffn_norm,
            self.w_router, self.correction_bias, self.vision_correction_bias, im_u8,
            num_valid_tokens if self.has_valid_tokens else None, positions,
            self.sh_gu_vals, self.sh_gu_scale_mma, self.sh_dn_vals, self.sh_dn_scale_mma,
            self.workspace, bvt_scratch, dummy_a, dummy_sf, routes_f16, topk_ids, topk_weights,
            shared_out, y_norm_buf, combined_out, resid1, ffn_pre, ffn_post, ffn_comb, self.handle,
        )
        return combined_out, (resid1, ffn_post, ffn_comb), ffn_pre


__all__ = ["PreparedDS41CustomMoELayerMegakernel"]
