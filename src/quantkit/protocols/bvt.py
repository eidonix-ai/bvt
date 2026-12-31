# SPDX-License-Identifier: Apache-2.0
"""Frozen BVT v4 / v4.1 Protocol Plugin (`--protocol=bvt`) for QuantKit.

Wraps `src/bvt_v41/turbo_codec.py` + `src/bvt_v41/cuda/bvt4_l16_turbo_prod.cu` + bundled canonical
LUTs (`src/bvt_v41/luts/*.npy`) with zero code duplication:
  - Presets via `--protocol-opt profile=flagship|fast` (default: `flagship`, `RATE_SBITS_FLAGSHIP` L=16,
    `mode_halo=1`, `scale_iters=1`).
  - Exact TP-shard `overhead_bpw(rate_id, rows, cols) = 16.0 / cols` (fixes 4x W2 overhead undercount).
  - Per-layer `prepare_layer()` cleanly resolves `hash_msb_d2` vs `pair_msb_swap` (Vernier 4.5/5.0).
  - Serving-exact `simulate_serving_linear()` applies `FWHT128 -> K32_PERM` BEFORE `MXFP8 bs=32`
    quantization, matching FLARE `PrepA` hardware order.
  - Mandatory Gate-0 bit-exact unpack oracle (`unpack_n32k64_to_w_hat`) verified pre- & post-`beta_fold`.
  - Fail-closed Gate-3 shard ABI validation rejecting legacy `"pair_msb"`, `RATE_SBITS` drift,
    LUT SHA-256 mismatches, and E4M3 `0x7F` NaN bytes.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file as st_save_file_pt

from bvt_v41.turbo_codec import (
    BvtV4EncoderContext,
    DEFAULT_TURBO_CU_PATH,
    FROZEN_ABI_SPEC,
    RATE_CODE_BPW,
    RATE_IDS,
    RATE_KSTEP,
    RATE_SBITS_FAST,
    RATE_SBITS_FLAGSHIP,
    SHA256_P1_4K_D4,
    SHA256_P1_8K_D2,
    SHA256_P2_4K_D4,
    SIGN_XOR_D2,
    SIGN_XOR_D4,
    TILE_LAYOUT_N32K64,
    encode_batch_matrices_n32k64,
    encode_coupled_vernier_n32k64,
    fwht128_k32perm_torch,
    inv_fwht128_k32perm_torch,
    load_bvt_v4_luts,
    unpack_n32k64_to_w_hat,
)
from quantkit.core.gates import GateFailureError
from quantkit.core.jit_cache import compile_cached_cuda_so, detect_cuda_arch
from quantkit.core.protocol import QuantProtocol, register_protocol
from quantkit.core.transforms import fake_quantize_activations
from quantkit.core.types import (
    EncodedMatrix,
    LayerContext,
    LayerPlan,
    ModelSpec,
    QuantBlock,
    QuantizedLayerArtifact,
    RatePoint,
    RuntimeCompatibility,
    TransformConstraints,
)

BVT_N01_MSE: Dict[int, float] = {
    0: 0.13745,
    1: 0.06939,
    3: 0.03525,
    5: 0.01775,
    6: 0.00920,
    7: 0.00483,
    12: 0.00259,
    8: 0.00132,
}

BVT_RATE_LABELS: Dict[int, str] = {
    0: "R150",
    1: "R200",
    3: "R250",
    5: "R300",
    6: "R350",
    7: "R400",
    12: "R450_VERN",
    8: "R500_VERN",
}

_PRESETS: Dict[str, Dict[str, Any]] = {
    "flagship": {
        "s_bits_profile": "flagship",
        "mode_halo": 1,
        "scale_iters": 1,
    },
    "fast": {
        "s_bits_profile": "fast",
        "mode_halo": 2,
        "scale_iters": 1,
    },
}

_ALLOWED_OPTION_KEYS = {
    "profile",
    "s_bits_profile",
    "mode_halo",
    "scale_iters",
    "luts_dir",
    "so_path",
    "grid_ctas",
    "enable_vernier",
    "cuda_arch",
}


def _s_bits_map_for(options: Mapping[str, Any]) -> Dict[int, int]:
    prof = str(options.get("s_bits_profile", "flagship")).lower()
    if prof == "flagship":
        return dict(RATE_SBITS_FLAGSHIP)
    if prof == "fast":
        return dict(RATE_SBITS_FAST)
    raise ValueError(f"Unsupported s_bits_profile={prof!r}; expected 'flagship' or 'fast'")


@register_protocol
class BVTProtocol(QuantProtocol):
    name = "bvt"
    abi_version = FROZEN_ABI_SPEC  # "bvt_v4_n32k64"

    def parse_options(self, raw_opts: Mapping[str, Any]) -> Dict[str, Any]:
        unknown = set(raw_opts.keys()) - _ALLOWED_OPTION_KEYS
        if unknown:
            raise ValueError(f"Unknown BVT protocol options: {sorted(unknown)}")
        profile = str(raw_opts.get("profile", "flagship")).strip().lower()
        if profile not in _PRESETS:
            raise ValueError(f"Unknown BVT profile={profile!r}; expected one of {sorted(_PRESETS)}")
        opts: Dict[str, Any] = {
            "profile": profile,
            **_PRESETS[profile],
            "luts_dir": None,
            "so_path": None,
            "grid_ctas": None,
            "enable_vernier": True,
            "cuda_arch": None,
        }
        for k, v in raw_opts.items():
            if k == "profile":
                continue
            opts[k] = v
        opts["mode_halo"] = int(opts["mode_halo"])
        opts["scale_iters"] = int(opts["scale_iters"])
        opts["enable_vernier"] = bool(opts["enable_vernier"])
        if opts["mode_halo"] not in (1, 2):
            raise ValueError(f"BVT mode_halo must be 1 or 2, got {opts['mode_halo']}")
        if opts["scale_iters"] < 1:
            raise ValueError(f"BVT scale_iters must be >= 1, got {opts['scale_iters']}")
        _s_bits_map_for(opts)
        return opts

    def abi_fingerprint(self, options: Mapping[str, Any]) -> str:
        s_map = _s_bits_map_for(options)
        payload = {
            "abi_version": self.abi_version,
            "tile_layout": TILE_LAYOUT_N32K64,
            "rate_ids": list(RATE_IDS),
            "rate_k_step": [RATE_KSTEP[r] for r in RATE_IDS],
            "rate_s_bits": [s_map[r] for r in RATE_IDS],
            "luts": self.lut_digests(options),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def lut_digests(self, options: Mapping[str, Any]) -> Dict[str, str]:
        luts = load_bvt_v4_luts(options.get("luts_dir"))
        out = {
            "p1_8k_d2": str(luts["p1_8k_d2_sha256"]),
            "p1_4k_d4": str(luts["p1_4k_d4_sha256"]),
        }
        if "p2_4k_d4_sha256" in luts:
            out["p2_4k_d4"] = str(luts["p2_4k_d4_sha256"])
        return out

    def kernel_source_sha(self, options: Mapping[str, Any]) -> str:
        return hashlib.sha256(DEFAULT_TURBO_CU_PATH.read_bytes()).hexdigest()

    def rate_menu(self, options: Mapping[str, Any]) -> Sequence[RatePoint]:
        pts: List[RatePoint] = [
            RatePoint(
                rate_id=r,
                label=BVT_RATE_LABELS[r],
                code_bpw=float(RATE_CODE_BPW[r]),
                n01_mse=float(BVT_N01_MSE[r]),
                group="primary",
                extra={"k_step": RATE_KSTEP[r]},
            )
            for r in RATE_IDS
        ]
        if options.get("enable_vernier", True):
            pts.extend(
                [
                    RatePoint(rate_id=12, label="R450_VERN", code_bpw=4.5, n01_mse=BVT_N01_MSE[12], group="vernier"),
                    RatePoint(rate_id=8, label="R500_VERN", code_bpw=5.0, n01_mse=BVT_N01_MSE[8], group="vernier"),
                ]
            )
        return pts

    def overhead_bpw(self, rate_id: int, rows: int, cols: int, options: Mapping[str, Any]) -> float:
        """Exact FP16 per-row scale overhead (`16 / cols`) on actual stored TP-shard width `cols`."""
        if cols <= 0:
            raise ValueError(f"cols must be positive, got {cols}")
        return 16.0 / float(cols)

    def transform_constraints(self, options: Mapping[str, Any]) -> TransformConstraints:
        # Phase 1: strictly pure H128 (`k_multiple=128`, `free_perm=(128,)`).
        # Hybrid H128+H64 (`k_multiple=64`, `free_perm=(128, 64)`) arrives in Phase 1.5.
        return TransformConstraints(
            n_multiple=32,
            k_multiple=128,
            allowed_free_perm_block_sizes=(128,),
            supports_hessian_ldlq=True,
            supports_row_fisher_weights=True,
            supports_scalar_beta_fold=True,
            requires_tp_sharding=True,
            scale_group_size=None,
            allows_bilinear_gauge=True,
            requires_activation_transform="fwht128_k32perm",
            native_serving_act_dtype="mxfp8_bs32",
        )

    def runtime_compatibility(self, options: Mapping[str, Any]) -> RuntimeCompatibility:
        return RuntimeCompatibility(
            engines=("flare>=0.7.11", "vllm-bvt"),
            min_compute_capability=(12, 0),
            hf_quant_method="bvt",
        )

    def create_context(self, device: torch.device, cache_dir: Path, options: Mapping[str, Any]) -> Any:
        so_path = options.get("so_path")
        if not so_path:
            so_path = compile_cached_cuda_so(
                protocol_name=self.name,
                kernel_name="bvt4_l16_turbo_prod",
                cu_path=DEFAULT_TURBO_CU_PATH,
                arch=options.get("cuda_arch") or detect_cuda_arch(device),
                cache_dir=cache_dir,
            )
        ctx = BvtV4EncoderContext(
            device=device,
            so_path=so_path,
            luts_dir=options.get("luts_dir"),
            grid_ctas=options.get("grid_ctas"),
        )
        return ctx

    def prepare_layer(
        self,
        layer_idx: int,
        layer_plan: LayerPlan,
        options: Mapping[str, Any],
    ) -> LayerContext:
        all_rates = [int(r) for rs in layer_plan.role_rates.values() for r in rs]
        has_vernier = any(r in (8, 12) for r in all_rates)
        sign_xor = SIGN_XOR_D4 if has_vernier else SIGN_XOR_D2
        return LayerContext(
            layer_idx=layer_idx,
            protocol_name=self.name,
            state={
                "has_vernier": has_vernier,
                "sign_xor_mode": sign_xor,
                "cuda_arch": options.get("cuda_arch") or detect_cuda_arch(),
            },
        )

    def prepare_hessian_batch(self, ctx: Any, h_list: Sequence[torch.Tensor]) -> List[Any]:
        return ctx.prep_ldlq_batch(list(h_list))

    def encode_matrix_batch(
        self,
        ctx: Any,
        w_list: Sequence[torch.Tensor],
        rate_id: int,
        prepped_hessians: Optional[Sequence[Any]],
        row_weights: Optional[Sequence[torch.Tensor]] = None,
        *,
        layer_ctx: Optional[LayerContext] = None,
        options: Mapping[str, Any],
    ) -> List[EncodedMatrix]:
        assert prepped_hessians is not None, "BVTProtocol requires calibrated LDLQ Hessians"
        rid = int(rate_id)
        s_map = _s_bits_map_for(options)
        sign_xor = (layer_ctx.state.get("sign_xor_mode") if layer_ctx else None) or (
            SIGN_XOR_D4 if rid in (8, 12) else SIGN_XOR_D2
        )
        scale_iters = int(options.get("scale_iters", 1))
        mode_halo = int(options.get("mode_halo", 1))

        if rid in (8, 12):
            assert ctx.lut_p2_g is not None and ctx.rms_p2 is not None, "Missing bundled P2_4K_D4 LUT"
            raw_results = []
            for idx, (w, ldlq) in enumerate(zip(w_list, prepped_hessians)):
                rw_i = row_weights[idx] if row_weights is not None else None
                raw_results.append(
                    encode_coupled_vernier_n32k64(
                        ctx,
                        w,
                        rid,
                        ldlq,
                        ctx.lut_p2_g,
                        ctx.rms_p2,
                        row_w=rw_i,
                        scale_iters=scale_iters,
                        mode_halo=mode_halo,
                        s_bits_map=s_map,
                    )
                )
        else:
            raw_results = encode_batch_matrices_n32k64(
                ctx,
                list(w_list),
                rid,
                list(prepped_hessians),
                row_w_list=list(row_weights) if row_weights is not None else None,
                scale_iters=scale_iters,
                mode_halo=mode_halo,
                s_bits_map=s_map,
                sign_xor_mode=sign_xor,
            )

        out: List[EncodedMatrix] = []
        for w, res in zip(w_list, raw_results):
            N, K = int(w.shape[0]), int(w.shape[1])
            codes_t = torch.from_numpy(np.ascontiguousarray(res["codes_u8"], dtype=np.uint8))
            rs_t = res["row_scale_fp16"].to(dtype=torch.float16, device="cpu").contiguous()
            # Recompute exact bit-identical hardware W_hat_h from serialized codes + FP16 scale
            # so Gate 0 is strictly 0.0e+00 with zero 1-ULP (inv_rms * lut_rms) drift!
            w_hat_h, w_hat = unpack_n32k64_to_w_hat(
                res["codes_u8"],
                rs_t,
                rid,
                s_bits_map=s_map,
                sign_xor_mode=sign_xor,
                luts=ctx.luts,
                n_k32_valid=K // 32,
                device=ctx.device,
            )
            diags: Dict[str, float] = {}
            if "direct_closed_frac" in res:
                diags["direct_closed_frac"] = float(res["direct_closed_frac"])
            out.append(
                EncodedMatrix(
                    rate_id=rid,
                    shape=(N, K),
                    tensors={"codes_u8": codes_t, "row_scale_fp16": rs_t},
                    w_hat=w_hat,
                    w_hat_transform=w_hat_h,
                    metadata={
                        "sign_xor_mode": sign_xor,
                        "s_bits_profile": str(options.get("s_bits_profile", "flagship")),
                        "n_k32_valid": K // 32,
                    },
                    diagnostics=diags,
                )
            )
        return out

    def unpack_matrix_oracle(
        self,
        ctx: Any,
        encoded: EncodedMatrix,
        *,
        layer_ctx: Optional[LayerContext] = None,
        options: Mapping[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        s_map = _s_bits_map_for(options)
        sign_xor = str(encoded.metadata["sign_xor_mode"])
        luts = getattr(ctx, "luts", None) if ctx is not None else load_bvt_v4_luts(options.get("luts_dir"))
        dev = getattr(ctx, "device", encoded.w_hat.device) if ctx is not None else encoded.w_hat.device
        return unpack_n32k64_to_w_hat(
            encoded.tensors["codes_u8"].cpu().numpy(),
            encoded.tensors["row_scale_fp16"],
            encoded.rate_id,
            s_bits_map=s_map,
            sign_xor_mode=sign_xor,
            luts=luts,
            n_k32_valid=int(encoded.metadata.get("n_k32_valid", encoded.shape[1] // 32)),
            device=dev,
        )

    def apply_scalar_beta_fold(
        self,
        encoded: EncodedMatrix,
        beta: float,
        *,
        options: Mapping[str, Any],
    ) -> EncodedMatrix:
        old_rs = encoded.tensors["row_scale_fp16"]
        new_rs = (old_rs.float() * float(beta)).to(torch.float16).contiguous()
        encoded.tensors["row_scale_fp16"] = new_rs
        # Recompute exact bit-identical hardware W_hat_h & W_hat after FP16 scale rounding!
        w_hat_h, w_hat = self.unpack_matrix_oracle(None, encoded, options=options)
        encoded.w_hat_transform = w_hat_h
        encoded.w_hat = w_hat
        return encoded

    def simulate_serving_linear(
        self,
        ctx: Any,
        x: torch.Tensor,
        encoded: EncodedMatrix,
        *,
        act_dtype: str,
        options: Mapping[str, Any],
    ) -> torch.Tensor:
        """Exact FLARE `PrepA` order: apply `FWHT128 -> K32_PERM` BEFORE `MXFP8 bs=32` quantization!"""
        x_h = fwht128_k32perm_torch(x.float())
        xq_h = fake_quantize_activations(x_h, act_dtype)
        return xq_h @ encoded.w_hat_transform.to(device=xq_h.device, dtype=torch.float32).t()

    def validate_layer_diagnostics(
        self,
        metrics: Mapping[str, float],
        *,
        layer_ctx: Optional[LayerContext] = None,
        options: Mapping[str, Any],
    ) -> None:
        """Reviewer Watchout #1: only enforce `direct_closed_frac >= 0.90` on single-plane SM120 `mode_halo=1`."""
        if "direct_closed_frac" not in metrics:
            return
        mode_halo = int(options.get("mode_halo", 1))
        has_vernier = bool(layer_ctx.state.get("has_vernier", False)) if layer_ctx else False
        cuda_arch = str(layer_ctx.state.get("cuda_arch", "")) if layer_ctx else ""
        # Never hard-fail on Vernier layers or GB10 (sm_121a) where R400 direct close is ~15.6%
        if mode_halo == 1 and (not has_vernier) and cuda_arch == "sm_120a":
            dcf = float(metrics["direct_closed_frac"])
            if dcf < 0.90:
                raise GateFailureError(
                    "GATE-2",
                    f"BVT single-plane SM120 direct_closed_frac={dcf:.4f} < 0.90 (mode_halo=1)",
                )

    def export_layer(
        self,
        layer_idx: int,
        block: QuantBlock,
        encoded_by_linear: Mapping[str, Sequence[EncodedMatrix]],
        tp_size: int,
        out_dir: Path,
        *,
        layer_ctx: LayerContext,
        model_spec: ModelSpec,
        encode_hash: str,
        options: Mapping[str, Any],
    ) -> QuantizedLayerArtifact:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        w13_list = list(encoded_by_linear["w13"])
        w2_flat = list(encoded_by_linear["w2"])
        n_experts = len(w13_list)
        assert len(w2_flat) == n_experts * tp_size

        i_full = int(model_spec.i_full)
        i_local = i_full // tp_size
        n_n32_g = i_full // 32
        n_n32_loc = i_local // 32

        has_vernier = bool(layer_ctx.state.get("has_vernier", False))
        sign_xor = str(layer_ctx.state.get("sign_xor_mode", SIGN_XOR_D4 if has_vernier else SIGN_XOR_D2))
        s_map = _s_bits_map_for(options)
        luts = load_bvt_v4_luts(options.get("luts_dir"))
        if has_vernier:
            lut_np = np.concatenate([luts["p1_4k_d4_u16"], luts["p2_4k_d4_u16"]]).astype(np.uint16)
            lut_p1_sha = SHA256_P1_4K_D4
            lut_p2_sha: Optional[str] = SHA256_P2_4K_D4
        else:
            lut_np = luts["p1_8k_d2_u16"].copy()
            lut_p1_sha = SHA256_P1_8K_D2
            lut_p2_sha = None
        lut_sha = hashlib.sha256(lut_np.tobytes()).hexdigest()
        lut_t = torch.from_numpy(lut_np.view(np.int16).copy()).view(torch.uint16)

        w1_rates_u8 = torch.tensor([e.rate_id for e in w13_list], dtype=torch.uint8)
        w2_rates_u8 = torch.tensor([w2_flat[e * tp_size].rate_id for e in range(n_experts)], dtype=torch.uint8)

        shard_paths: List[Path] = []
        meta_paths: List[Path] = []

        for r in range(tp_size):
            w1_chunks: List[torch.Tensor] = []
            w1_offs: List[int] = []
            w1_sc = torch.empty((n_experts, 2 * i_local), dtype=torch.float16)
            cur_o1 = 0
            w2_chunks: List[torch.Tensor] = []
            w2_offs: List[int] = []
            w2_sc = torch.empty((n_experts, int(model_spec.h_dim)), dtype=torch.float16)
            cur_o2 = 0

            s0, s1 = r * i_local, (r + 1) * i_local
            for e in range(n_experts):
                c1 = w13_list[e].tensors["codes_u8"]  # [2*n_n32_g, n_k64, sb]
                c1_r = torch.cat(
                    [
                        c1[r * n_n32_loc : (r + 1) * n_n32_loc],
                        c1[n_n32_g + r * n_n32_loc : n_n32_g + (r + 1) * n_n32_loc],
                    ],
                    dim=0,
                ).contiguous().reshape(-1)
                w1_offs.append(cur_o1)
                w1_chunks.append(c1_r)
                cur_o1 += int(c1_r.numel())
                sc1 = w13_list[e].tensors["row_scale_fp16"]
                w1_sc[e, :i_local].copy_(sc1[s0:s1])
                w1_sc[e, i_local:].copy_(sc1[i_full + s0 : i_full + s1])

                enc2 = w2_flat[e * tp_size + r]
                c2_r = enc2.tensors["codes_u8"].contiguous().reshape(-1)
                w2_offs.append(cur_o2)
                w2_chunks.append(c2_r)
                cur_o2 += int(c2_r.numel())
                w2_sc[e].copy_(enc2.tensors["row_scale_fp16"])

            st_tensors = {
                "w1_codes": torch.cat(w1_chunks).contiguous(),
                "w1_expert_offsets": torch.tensor(w1_offs, dtype=torch.int64),
                "w1_expert_rates": w1_rates_u8,
                "w1_row_scales": w1_sc.contiguous(),
                "w2_codes": torch.cat(w2_chunks).contiguous(),
                "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
                "w2_expert_rates": w2_rates_u8,
                "w2_row_scales": w2_sc.contiguous(),
                "codebook_lut_u16": lut_t,
            }
            st_path = out_dir / f"layer_{layer_idx:02d}_r{r}.safetensors"
            tmp_st = out_dir / f".tmp_layer_{layer_idx:02d}_r{r}.{os.getpid()}.safetensors"
            st_save_file_pt(
                st_tensors,
                str(tmp_st),
                metadata={
                    "quantkit_encode_hash": encode_hash,
                    "bvt_abi_version": self.abi_version,
                    "bvt_layer": str(layer_idx),
                    "bvt_rank": str(r),
                },
            )
            os.replace(tmp_st, st_path)

            meta = {
                "codec": "HYB-E4M3",
                "codec_contract": "bvt_pair_e4m3_v1",
                "abi_version": self.abi_version,
                "format": "bvt_v4_n32k64",
                "codebook": "e4m3_pair8k",
                "tile_layout": TILE_LAYOUT_N32K64,
                "sign_xor_mode": sign_xor,
                "rate_ids": list(RATE_IDS),
                "rate_k_step": [RATE_KSTEP[x] for x in RATE_IDS],
                "rate_s_bits": [s_map[x] for x in RATE_IDS],
                "lut_plane1_sha256": lut_p1_sha,
                "lut_plane2_sha256": lut_p2_sha,
                "vernier_delta": 2 if has_vernier else None,
                "eidocal_ptq_version": "1.2.1",
                "bvt_allocator": "quantkit_joint_kkt_ebmoe_sqrt_rc_cmin0",
                "quantkit_encode_hash": encode_hash,
                "gated": True,
                "activation": block.activation,
                "swiglu_limit": block.swiglu_limit,
                "apply_h128_in": True,
                "apply_h128_mid": True,
                "w2_output_h512_fused": False,
                "num_experts": n_experts,
                "hidden_in": int(model_spec.h_dim),
                "intermediate": i_local,
                "tp_degree": tp_size,
                "tp_rank": r,
                "layer": layer_idx,
                "lut": {
                    "tensor_name": "codebook_lut_u16",
                    "lut_entries": int(lut_np.shape[-1]),
                    "num_luts": 1,
                    "sign_xor_mode": sign_xor,
                    "sha256": lut_sha,
                },
            }
            meta_p = out_dir / f"layer_{layer_idx:02d}_r{r}.json"
            tmp_m = out_dir / f".tmp_layer_{layer_idx:02d}_r{r}.{os.getpid()}.json"
            tmp_m.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_m, meta_p)
            shard_paths.append(st_path)
            meta_paths.append(meta_p)

        return QuantizedLayerArtifact(
            layer_idx=layer_idx,
            tp_size=tp_size,
            shard_paths=shard_paths,
            meta_paths=meta_paths,
            metrics={},
            encode_hash=encode_hash,
        )

    def validate_shard_abi(self, shard_path: Path, meta_path: Path, options: Mapping[str, Any]) -> None:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("tile_layout") != TILE_LAYOUT_N32K64:
            raise GateFailureError(
                "GATE-3", f"{meta_path.name}: tile_layout={meta.get('tile_layout')!r} != {TILE_LAYOUT_N32K64!r}"
            )
        sx = meta.get("sign_xor_mode")
        if sx not in (SIGN_XOR_D2, SIGN_XOR_D4):
            raise GateFailureError(
                "GATE-3", f"{meta_path.name}: forbidden/legacy sign_xor_mode={sx!r} (expected {SIGN_XOR_D2!r} or {SIGN_XOR_D4!r})"
            )
        expected_sbits = [_s_bits_map_for(options)[r] for r in RATE_IDS]
        if list(meta.get("rate_ids") or []) != list(RATE_IDS):
            raise GateFailureError("GATE-3", f"{meta_path.name}: rate_ids mismatch")
        if list(meta.get("rate_s_bits") or []) != expected_sbits:
            raise GateFailureError(
                "GATE-3",
                f"{meta_path.name}: rate_s_bits={meta.get('rate_s_bits')} != expected {expected_sbits}",
            )

        with safe_open(str(shard_path), framework="numpy") as f:
            keys = set(f.keys())
            lut_key = next((k for k in keys if k.endswith("codebook_lut_u16")), None)
            if lut_key is None:
                raise GateFailureError("GATE-3", f"{shard_path.name}: missing codebook_lut_u16 tensor")
            lut_arr = f.get_tensor(lut_key).astype(np.uint16, copy=False)
            u8 = lut_arr.view(np.uint8)
            if bool(np.any((u8 & 0x7F) == 0x7F)):
                raise GateFailureError("GATE-3", f"{shard_path.name}: E4M3 0x7F NaN byte in codebook_lut_u16!")

            if sx == SIGN_XOR_D2:
                sha = hashlib.sha256(lut_arr.tobytes()).hexdigest()
                if sha != SHA256_P1_8K_D2:
                    raise GateFailureError("GATE-3", f"{shard_path.name}: P1_8K_D2 SHA mismatch {sha}")
            else:
                if lut_arr.size == 4096:
                    sha1 = hashlib.sha256(lut_arr[:2048].tobytes()).hexdigest()
                    sha2 = hashlib.sha256(lut_arr[2048:].tobytes()).hexdigest()
                    if sha1 != SHA256_P1_4K_D4 or sha2 != SHA256_P2_4K_D4:
                        raise GateFailureError(
                            "GATE-3", f"{shard_path.name}: Vernier LUT SHA mismatch ({sha1[:12]}, {sha2[:12]})"
                        )
                elif lut_arr.size == 2048:
                    sha1 = hashlib.sha256(lut_arr.tobytes()).hexdigest()
                    if sha1 != SHA256_P1_4K_D4:
                        raise GateFailureError("GATE-3", f"{shard_path.name}: P1_4K_D4 SHA mismatch {sha1}")
                else:
                    raise GateFailureError("GATE-3", f"{shard_path.name}: invalid D4 LUT size {lut_arr.size}")

    def quantization_config_dict(
        self,
        layer_artifacts: Sequence[QuantizedLayerArtifact],
        alloc_summary: Mapping[str, Any],
        model_spec: ModelSpec,
        options: Mapping[str, Any],
    ) -> Dict[str, Any]:
        s_map = _s_bits_map_for(options)
        has_any_vernier = False
        for art in layer_artifacts:
            for mp in art.meta_paths:
                if mp.is_file():
                    md = json.loads(mp.read_text(encoding="utf-8"))
                    if md.get("sign_xor_mode") == SIGN_XOR_D4:
                        has_any_vernier = True
        return {
            "quant_method": "bvt",
            "codec": "HYB-E4M3",
            "codec_contract": "bvt_pair_e4m3_v1",
            "abi_version": self.abi_version,
            "tile_layout": TILE_LAYOUT_N32K64,
            "sign_xor_mode": "per_layer" if has_any_vernier else SIGN_XOR_D2,
            "rate_ids": list(RATE_IDS),
            "rate_k_step": [RATE_KSTEP[r] for r in RATE_IDS],
            "rate_s_bits": [s_map[r] for r in RATE_IDS],
            "lut_plane1_sha256": SHA256_P1_4K_D4 if has_any_vernier else SHA256_P1_8K_D2,
            "lut_plane2_sha256": SHA256_P2_4K_D4 if has_any_vernier else None,
            "vernier_delta": 2 if has_any_vernier else None,
            "effective_bpw": alloc_summary.get("realized_eff_bpw"),
            "tp_degree": int(model_spec.tp_size),
            "moe_layers": sorted(int(a.layer_idx) for a in layer_artifacts),
            "num_experts": int(model_spec.num_experts),
            "hidden_in": int(model_spec.h_dim),
            "intermediate": int(model_spec.i_local),
            "activation": model_spec.hidden_act,
            "swiglu_limit": model_spec.swiglu_limit,
            "apply_h128_in": True,
            "apply_h128_mid": True,
            "w2_output_h512_fused": False,
            "bvt_allocator": "quantkit_joint_kkt_ebmoe_sqrt_rc_cmin0",
            "eidocal_ptq_version": "1.2.1",
            "bvt_manifest": "bvt_manifest.json",
        }


# Register friendly aliases
register_protocol(BVTProtocol, aliases=("bvt-v41", "bvt4"))
