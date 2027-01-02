# SPDX-License-Identifier: Apache-2.0
"""Generic Hugging Face MoE / Dense Adapter (`HFMoEAdapter`) for QuantKit.

Auto-extracts `ModelSpec` cleanly from `config.json`, tokenizer metadata, and safetensors index:
  - Extracts `swiglu_limit`, `hidden_act`, `h_dim`, `i_full`, `i_local`, `num_experts`, `top_k`,
    `bos_token_id`, `eos_token_ids`, `pad_token_id`, `has_chat_template`, and `chat_family`.
  - Handles BOTH unfused (`experts.{e}.{gate,up,down}_proj.weight`) and fused
    (`experts.gate_up_proj`, `experts.down_proj`) MoE layouts.
  - GPU-dequantizes base `MXFP8` (`weight_scale_inv` UE8M0) or `FP8` weights on load.
  - Exact `is_replaced_weight_key()` strips BOTH base expert weights AND orphaned `weight_scale_inv`
    for encoded layers while preserving untouched MTP, shared experts, embeddings, and attention.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch
from safetensors import safe_open

from quantkit.core.exporter import load_base_weight_map
from quantkit.core.transforms import normalize_activation_name
from quantkit.core.types import (
    BatchParityReport,
    CaptureStrategy,
    LayerBank,
    LinearSpec,
    ModelSpec,
    QuantBlock,
    SwiGLUMoEBlock,
)
from .base import ModelAdapter, register_adapter, run_incremental_batch_parity

_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_EXPERT_UNFUSED_RE = re.compile(r"(?:^|\.)experts\.\d+\.(?:gate_proj|up_proj|down_proj|w1|w2|w3)\.(?:weight|weight_scale_inv|scale)$")
_EXPERT_FUSED_RE = re.compile(r"(?:^|\.)experts\.(?:gate_up_proj|down_proj|w13_weight|w2_weight)(?:_scale_inv)?$")


@torch.no_grad()
def dequant_base_weight_tensor(
    wt: torch.Tensor,
    sc: Optional[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Dequantize base MXFP8 (UE8M0 bs=32) or FP8 block/row-scaled tensor to BF16 on CPU."""
    if sc is None:
        return wt.to(torch.bfloat16)
    w_f = wt.to(device=device, dtype=torch.float32)
    if sc.dtype == torch.uint8:
        sc_i = sc.to(device=device, dtype=torch.int32)
        scale = torch.ldexp(torch.ones_like(sc_i, dtype=torch.float32), sc_i - 127)
        r, c = int(w_f.shape[-2]), int(w_f.shape[-1])
        return (w_f.view(*w_f.shape[:-2], r, c // 32, 32) * scale.unsqueeze(-1)).view(*w_f.shape).to(torch.bfloat16).cpu()
    # Float block/channel scale_inv
    sc_f = sc.to(device=device, dtype=torch.float32)
    if sc_f.shape == w_f.shape:
        return (w_f * sc_f).to(torch.bfloat16).cpu()
    if sc_f.ndim == 2 and w_f.ndim == 2:
        br = w_f.shape[0] // sc_f.shape[0]
        bc = w_f.shape[1] // sc_f.shape[1]
        return (w_f * sc_f.repeat_interleave(br, dim=0).repeat_interleave(bc, dim=1)).to(torch.bfloat16).cpu()
    return (w_f * sc_f).to(torch.bfloat16).cpu()


def _detect_chat_family(model_type: str, architectures: Sequence[str]) -> str:
    joined = f"{model_type} {' '.join(architectures)}".lower()
    if "glm" in joined:
        return "glm"
    if "deepseek" in joined:
        return "deepseek"
    if "qwen" in joined:
        return "qwen"
    if "gpt_oss" in joined or "harmony" in joined:
        return "harmony"
    return "generic"


def _extract_swiglu_limit(cfg: Mapping[str, Any]) -> Optional[float]:
    for key in ("swiglu_limit", "mlp_swiglu_limit", "activation_clamp", "swiglu_clip"):
        val = cfg.get(key)
        if val is not None:
            return float(val)
    return None


@register_adapter
class HFMoEAdapter(ModelAdapter):
    name = "hf_moe"
    version = "1.0"
    _priority = 10

    @classmethod
    def matches(cls, config_dict: Mapping[str, Any], weight_keys: Sequence[str] = ()) -> bool:
        return True  # Generic fallback for all standard HF transformers architectures

    def inspect_model(
        self,
        model_dir: Path,
        tp_size: int,
        *,
        trust_remote_code: bool = False,
    ) -> ModelSpec:
        model_dir = Path(model_dir)
        raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        # Handle multimodal nested text_config cleanly (e.g. GLM-V, Qwen-VL)
        tcfg = raw_cfg.get("text_config") if isinstance(raw_cfg.get("text_config"), dict) else raw_cfg

        model_type = str(tcfg.get("model_type") or raw_cfg.get("model_type") or "unknown")
        archs = tuple(str(a) for a in (raw_cfg.get("architectures") or ()))
        num_layers = int(tcfg.get("num_hidden_layers") or tcfg.get("num_layers") or 0)
        h_dim = int(tcfg.get("hidden_size") or 0)
        num_experts = int(
            tcfg.get("num_local_experts")
            or tcfg.get("n_routed_experts")
            or tcfg.get("num_experts")
            or 1
        )
        i_full = int(
            tcfg.get("moe_intermediate_size")
            or tcfg.get("intermediate_size")
            or 0
        )
        top_k = int(tcfg.get("num_experts_per_tok") or tcfg.get("top_k") or 1)
        first_moe = int(tcfg.get("first_k_dense_replace") or 0)
        mtp_count = int(tcfg.get("num_nextn_predict_layers") or 0)

        quant_layers = tuple(range(first_moe, num_layers))
        mtp_layers = tuple(range(num_layers, num_layers + mtp_count)) if mtp_count > 0 else ()

        hidden_act = normalize_activation_name(str(tcfg.get("hidden_act") or "silu"))
        swiglu_limit = _extract_swiglu_limit(tcfg) or _extract_swiglu_limit(raw_cfg)

        # Detect base weight format & layer key prefix from index
        base_fmt = "bf16"
        layer_prefix = "model.layers."
        mlp_attr = "mlp"
        try:
            wm = load_base_weight_map(model_dir)
            if any(k.endswith(".weight_scale_inv") for k in wm):
                qcfg = raw_cfg.get("quantization_config") or {}
                qmethod = str(qcfg.get("quant_method", "")).lower()
                base_fmt = "mxfp8_bs32" if "mxfp8" in qmethod else "fp8_block128"
            for k in wm:
                m = re.match(r"^(.*?(?:^|\.)layers\.)\d+\.", k)
                if m:
                    layer_prefix = m.group(1)
                    for cand in (".mlp.", ".ffn.", ".block_sparse_moe."):
                        if cand in k:
                            mlp_attr = cand.strip(".")
                            break
                    break
        except FileNotFoundError:
            pass

        # Tokenizer metadata (read JSON directly so inspect_model stays zero-CUDA & fast!)
        bos_id = tcfg.get("bos_token_id", raw_cfg.get("bos_token_id"))
        pad_id = tcfg.get("pad_token_id", raw_cfg.get("pad_token_id"))
        eos_raw = tcfg.get("eos_token_id", raw_cfg.get("eos_token_id"))
        if isinstance(eos_raw, list):
            eos_ids = tuple(int(x) for x in eos_raw)
        elif eos_raw is not None:
            eos_ids = (int(eos_raw),)
        else:
            eos_ids = ()

        tc_path = model_dir / "tokenizer_config.json"
        has_tmpl = any(model_dir.glob("chat_template*"))
        if tc_path.is_file():
            try:
                tc = json.loads(tc_path.read_text(encoding="utf-8"))
                if tc.get("chat_template"):
                    has_tmpl = True
            except Exception:
                pass

        tp = int(tp_size)
        if tp < 1:
            raise ValueError(f"tp_size must be >= 1, got {tp_size!r}")
        if i_full > 0 and i_full % tp != 0:
            raise ValueError(f"i_full={i_full} is not divisible by tp_size={tp}")

        return ModelSpec(
            model_id=str(model_dir),
            model_type=model_type,
            architectures=archs,
            num_layers=num_layers,
            quant_layers=quant_layers + mtp_layers,
            loop_layers=(),
            mtp_layers=mtp_layers,
            h_dim=h_dim,
            i_full=i_full,
            tp_size=tp,
            i_local=i_full // tp if i_full > 0 else 0,
            num_experts=num_experts,
            top_k=top_k,
            hidden_act=hidden_act,
            swiglu_limit=swiglu_limit,
            base_weight_format=base_fmt,
            bos_token_id=int(bos_id) if bos_id is not None else None,
            eos_token_ids=eos_ids,
            pad_token_id=int(pad_id) if pad_id is not None else None,
            has_chat_template=has_tmpl,
            chat_family=_detect_chat_family(model_type, archs),
            extra={"layer_prefix": layer_prefix, "mlp_attr": mlp_attr},
        )

    def select_capture_strategy(
        self,
        spec: ModelSpec,
        gpus: Sequence[int],
        avail_nvme_gb: float,
        avail_ram_gb: float,
    ) -> CaptureStrategy:
        # Estimate total routed expert BF16 footprint
        est_params = len(spec.quant_layers) * max(spec.num_experts, 1) * 3 * spec.h_dim * spec.i_full
        est_gb = (est_params * 2.0) / float(1024 ** 3)
        # Use TP_SHARDED_HOOKS when model comfortably fits across GPUs (e.g. <= 180 GB on 4x96 GB)
        if est_gb > 0 and est_gb <= max(len(gpus), 1) * 55.0:
            return CaptureStrategy.TP_SHARDED_HOOKS
        return CaptureStrategy.ROLLING_WAVE

    def verify_batch_parity(
        self,
        model_dir: Path,
        spec: ModelSpec,
        sample_input_ids: torch.Tensor,
        sample_real_lens: torch.Tensor,
        batch_seqs: int,
        gpus: Sequence[int],
        *,
        rel_l2_tol: float = 5e-3,
        routing_match_tol: float = 0.99,
        strict: bool = False,
    ) -> BatchParityReport:
        if batch_seqs <= 1:
            return BatchParityReport(
                tested_batch_seqs=1,
                effective_batch_seqs=1,
                max_rel_l2=0.0,
                min_routing_exact_match=1.0,
                variable_len_pad_probe_passed=True,
                fell_back_to_b1=False,
            )
        from transformers import AutoModelForCausalLM

        dev = torch.device(f"cuda:{gpus[0]}" if (gpus and torch.cuda.is_available()) else "cpu")
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), torch_dtype=torch.bfloat16, device_map="auto" if dev.type == "cuda" else None
        )
        model.eval()
        layers_mod = getattr(getattr(model, "model", model), "layers")
        probe_layers = sorted({0, spec.quant_layers[0]} & set(range(len(layers_mod))))

        with torch.no_grad():
            emb = model.get_input_embeddings()(sample_input_ids.to(dev))

        def _run_layer(lay: int, h_in: torch.Tensor, rlens: torch.Tensor, bsz: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            outs = []
            n = int(h_in.shape[0])
            seq_len = int(h_in.shape[1])
            for b0 in range(0, n, bsz):
                b1 = min(n, b0 + bsz)
                sub_h = h_in[b0:b1].to(dev)
                pos = torch.arange(seq_len, device=dev).unsqueeze(0).expand(b1 - b0, -1)
                mask = (torch.arange(seq_len, device=dev).unsqueeze(0) < rlens[b0:b1].to(dev).unsqueeze(1)).long()
                out = layers_mod[lay](sub_h, attention_mask=mask, position_ids=pos)
                y = out[0] if isinstance(out, tuple) else out
                outs.append(y.cpu())
            return torch.cat(outs, dim=0), None

        rep = run_incremental_batch_parity(
            layer_indices=probe_layers,
            run_layer_fn=_run_layer,
            init_hidden_b1=emb.cpu(),
            real_lens=sample_real_lens,
            batch_seqs=batch_seqs,
            rel_l2_tol=rel_l2_tol,
            routing_match_tol=routing_match_tol,
            strict=strict,
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return rep

    def capture_route_counts(
        self,
        model_dir: Path,
        spec: ModelSpec,
        input_ids: torch.Tensor,
        real_lens: torch.Tensor,
        effective_batch_seqs: int,
        gpus: Sequence[int],
    ) -> Dict[int, List[int]]:
        """Forward-hook routing-count capture for standard HF MoE models."""
        from transformers import AutoModelForCausalLM

        dev = torch.device(f"cuda:{gpus[0]}" if (gpus and torch.cuda.is_available()) else "cpu")
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), torch_dtype=torch.bfloat16, device_map="auto" if dev.type == "cuda" else None
        )
        model.eval()
        rc_acc = {lay: torch.zeros(max(spec.num_experts, 1), dtype=torch.int64) for lay in spec.quant_layers}
        hooks = []
        layers_mod = getattr(getattr(model, "model", model), "layers")

        for lay in spec.quant_layers:
            if lay >= len(layers_mod):
                continue
            mlp = getattr(layers_mod[lay], spec.extra.get("mlp_attr", "mlp"), None)
            gate = getattr(mlp, "gate", None) if mlp is not None else None
            if gate is None:
                continue

            def _make_hook(li: int):
                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    logits = out[0] if isinstance(out, tuple) else out
                    top_idx = torch.topk(logits.float(), k=spec.top_k, dim=-1).indices.reshape(-1).cpu()
                    rc_acc[li] += torch.bincount(top_idx, minlength=spec.num_experts)

                return _hook

            hooks.append(gate.register_forward_hook(_make_hook(lay)))

        n_seq = int(input_ids.shape[0])
        with torch.no_grad():
            for b0 in range(0, n_seq, effective_batch_seqs):
                b1 = min(n_seq, b0 + effective_batch_seqs)
                sub = input_ids[b0:b1].to(dev)
                T = int(sub.shape[1])
                mask = (torch.arange(T, device=dev).unsqueeze(0) < real_lens[b0:b1].to(dev).unsqueeze(1)).long()
                model(input_ids=sub, attention_mask=mask, use_cache=False)

        for h in hooks:
            h.remove()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {lay: cnt.tolist() for lay, cnt in rc_acc.items()}

    def stream_layer_banks(
        self,
        model_dir: Path,
        spec: ModelSpec,
        input_ids: torch.Tensor,
        real_lens: torch.Tensor,
        effective_batch_seqs: int,
        layers_needed: set[int],
        tmp_banks_dir: Path,
        gpus: Sequence[int],
    ) -> Iterator[LayerBank]:
        """Hook-based pad-free activation capture yielding one `LayerBank` per needed layer."""
        from transformers import AutoModelForCausalLM

        tmp_banks_dir = Path(tmp_banks_dir)
        tmp_banks_dir.mkdir(parents=True, exist_ok=True)
        dev = torch.device(f"cuda:{gpus[0]}" if (gpus and torch.cuda.is_available()) else "cpu")
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), torch_dtype=torch.bfloat16, device_map="auto" if dev.type == "cuda" else None
        )
        model.eval()
        layers_mod = getattr(getattr(model, "model", model), "layers")

        x_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in layers_needed}
        r_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in layers_needed}
        cur_mask: List[torch.Tensor] = []
        hooks = []

        for lay in sorted(layers_needed):
            if lay >= len(layers_mod):
                continue
            mlp = getattr(layers_mod[lay], spec.extra.get("mlp_attr", "mlp"), None)
            if mlp is None:
                continue

            def _make_pre(li: int):
                def _pre(_mod: Any, inp: Any) -> None:
                    h = inp[0].detach().reshape(-1, spec.h_dim)
                    vm = cur_mask[0].reshape(-1).to(h.device)
                    x_buf[li].append(h[vm].to(torch.bfloat16).cpu())
                    gate = getattr(_mod, "gate", None)
                    if gate is not None:
                        logits = gate(h[vm])
                        logits = logits[0] if isinstance(logits, tuple) else logits
                        top_idx = torch.topk(logits.float(), k=spec.top_k, dim=-1).indices
                        r_buf[li].append(top_idx.to(torch.int32).cpu())

                return _pre

            hooks.append(mlp.register_forward_pre_hook(_make_pre(lay)))

        n_seq = int(input_ids.shape[0])
        with torch.no_grad():
            for b0 in range(0, n_seq, effective_batch_seqs):
                b1 = min(n_seq, b0 + effective_batch_seqs)
                sub = input_ids[b0:b1].to(dev)
                T = int(sub.shape[1])
                vm = torch.arange(T, device=dev).unsqueeze(0) < real_lens[b0:b1].to(dev).unsqueeze(1)
                cur_mask[:] = [vm]
                model(input_ids=sub, attention_mask=vm.long(), use_cache=False)

        for h in hooks:
            h.remove()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for lay in sorted(layers_needed):
            x_cat = torch.cat(x_buf.pop(lay), dim=0)
            r_cat = torch.cat(r_buf.pop(lay), dim=0) if r_buf.get(lay) else None
            bp = tmp_banks_dir / f"layer_{lay:02d}.pt"
            torch.save({"X": x_cat, "route_ids": r_cat}, bp)
            yield LayerBank(layer_idx=lay, x_cpu=x_cat, route_ids=r_cat, disk_paths=(bp,))

    def load_layer_block(
        self,
        model_dir: Path,
        spec: ModelSpec,
        layer_idx: int,
        device: torch.device,
    ) -> QuantBlock:
        model_dir = Path(model_dir)
        wm = load_base_weight_map(model_dir)
        prefix = str(spec.extra.get("layer_prefix", "model.layers."))
        mlp_attr = str(spec.extra.get("mlp_attr", "mlp"))
        base = f"{prefix}{layer_idx}.{mlp_attr}.experts" if mlp_attr else f"{prefix}{layer_idx}.experts"

        n_e = max(int(spec.num_experts), 1)
        w_gate = torch.empty((n_e, spec.i_full, spec.h_dim), dtype=torch.bfloat16)
        w_up = torch.empty((n_e, spec.i_full, spec.h_dim), dtype=torch.bfloat16)
        w_down = torch.empty((n_e, spec.h_dim, spec.i_full), dtype=torch.bfloat16)

        # Check fused layout first (`experts.gate_up_proj`, `experts.down_proj`)
        fused_gu = f"{base}.gate_up_proj"
        fused_dn = f"{base}.down_proj"
        if fused_gu in wm and fused_dn in wm:
            with safe_open(str(model_dir / wm[fused_gu]), framework="pt", device="cpu") as f:
                gu = f.get_tensor(fused_gu)
                sc = f.get_tensor(f"{fused_gu}_scale_inv") if f"{fused_gu}_scale_inv" in f.keys() else None
                gu_bf16 = dequant_base_weight_tensor(gu, sc, device)
            with safe_open(str(model_dir / wm[fused_dn]), framework="pt", device="cpu") as f:
                dn = f.get_tensor(fused_dn)
                sc = f.get_tensor(f"{fused_dn}_scale_inv") if f"{fused_dn}_scale_inv" in f.keys() else None
                dn_bf16 = dequant_base_weight_tensor(dn, sc, device)
            half = gu_bf16.shape[-2] // 2
            w_gate.copy_(gu_bf16[:, :half, :])
            w_up.copy_(gu_bf16[:, half:, :])
            w_down.copy_(dn_bf16)
        else:
            by_file: Dict[str, List[Tuple[int, str, str]]] = {}
            for e in range(n_e):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    kw = f"{base}.{e}.{proj}.weight"
                    if kw not in wm:
                        raise KeyError(f"Expected expert weight key {kw!r} missing from safetensors index")
                    by_file.setdefault(wm[kw], []).append((e, proj, kw))
            for fname, items in by_file.items():
                with safe_open(str(model_dir / fname), framework="pt", device="cpu") as f:
                    keys_f = set(f.keys())
                    for e, proj, kw in items:
                        ks = kw.replace(".weight", ".weight_scale_inv")
                        wt = f.get_tensor(kw)
                        sc = f.get_tensor(ks) if ks in keys_f else None
                        bf16 = dequant_base_weight_tensor(wt, sc, device)
                        if proj == "gate_proj":
                            w_gate[e].copy_(bf16)
                        elif proj == "up_proj":
                            w_up[e].copy_(bf16)
                        else:
                            w_down[e].copy_(bf16)

        return SwiGLUMoEBlock(
            layer_idx=layer_idx,
            num_experts=n_e,
            activation=spec.hidden_act,
            swiglu_limit=spec.swiglu_limit,
            linears={
                "gate": LinearSpec(name="gate", weight=w_gate, role="gate", tp_split_axis=0),
                "up": LinearSpec(name="up", weight=w_up, role="up", tp_split_axis=0),
                "down": LinearSpec(name="down", weight=w_down, role="down", tp_split_axis=1),
            },
        )

    def is_replaced_weight_key(self, key: str, encoded_layers: set[int], spec: ModelSpec) -> bool:
        m = _LAYER_IDX_RE.search(key)
        if m is None or int(m.group(1)) not in encoded_layers:
            return False
        return bool(_EXPERT_UNFUSED_RE.search(key) or _EXPERT_FUSED_RE.search(key))
