# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stock-Flare weight container, byte ledger, and safetensors I/O for Zero-SMEM BVT v3.2 MoE."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

try:
    from ignition.preparation.tensor_metadata import record_numeric_tensor as _ignition_record_numeric_tensor
except ImportError:  # pragma: no cover
    _ignition_record_numeric_tensor = None

BVT32_RATE_B: tuple[int, ...] = (14, 16, 18, 20, 22, 24, 28, 32, 32)
BVT32_RATE_CODE_BPW: tuple[float, ...] = (1.75, 2.00, 2.25, 2.50, 2.75, 3.00, 3.50, 4.00, 4.00)
BVT32_RATE_BPW: tuple[float, ...] = tuple(b + 0.0625 for b in BVT32_RATE_CODE_BPW)
BVT32_RATE_NAMES: tuple[str, ...] = (
    "BVT32_175", "BVT32_200", "BVT32_225", "BVT32_250",
    "BVT32_275", "BVT32_300", "BVT32_350", "BVT32_400_RAW", "BVT32_400_DUAL2",
)
NUM_BVT32_RATES: int = len(BVT32_RATE_B)

BVT_V32_PERSISTENT_TENSOR_FIELDS: tuple[str, ...] = (
    "w1_codes",
    "w1_expert_offsets",
    "w1_expert_rates",
    "w1_row_scales",
    "w1_sfb_delta",
    "w2_codes",
    "w2_expert_offsets",
    "w2_expert_rates",
    "w2_row_scales",
    "w2_sfb_delta",
)


def align_up(n: int, align: int) -> int:
    return (int(n) + align - 1) // align * align


def rate_sb_bytes(rate_id: int) -> int:
    rid = int(rate_id)
    if not (0 <= rid < NUM_BVT32_RATES):
        raise ValueError(f"Invalid BVT v3.2 rate_id {rid}; expected 0..{NUM_BVT32_RATES - 1}")
    return 32 * BVT32_RATE_B[rid]


def expert_code_bytes_v32(rate_id: int, n_out: int, k_in: int) -> int:
    if n_out % 16 != 0 or k_in % 128 != 0:
        raise ValueError(f"BVT v3.2 requires N%16==0 and K%128==0, got ({n_out}, {k_in})")
    return (int(n_out) // 16) * (int(k_in) // 128) * rate_sb_bytes(rate_id)


def expert_sfb_delta_bytes_v32(n_out: int, k_in: int) -> int:
    if n_out % 16 != 0 or k_in % 128 != 0:
        raise ValueError(f"BVT v3.2 requires N%16==0 and K%128==0, got ({n_out}, {k_in})")
    return (int(n_out) // 16) * (int(k_in) // 128) * 16


def record_numeric_tensor(t: Any) -> Any:
    if t is None:
        return t
    if _ignition_record_numeric_tensor is not None and _HAS_TORCH and isinstance(t, torch.Tensor):
        _ignition_record_numeric_tensor(t)
    return t


def _tensor_shape(t: Any) -> tuple[int, ...]:
    return tuple(int(d) for d in t.shape)


def _tensor_nbytes(t: Any) -> int:
    if _HAS_TORCH and isinstance(t, torch.Tensor):
        return int(t.numel() * t.element_size())
    return int(np.asarray(t).nbytes)


def _to_numpy(t: Any) -> np.ndarray:
    if _HAS_TORCH and isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy()
    return np.asarray(t)


def _narrow_view_1(t: Any) -> Any:
    if _HAS_TORCH and isinstance(t, torch.Tensor):
        return t.narrow(0, 0, 1)
    return np.asarray(t)[:1]


def record_bvt_v32_expert_tensors(weights: "BVTv32MoEWeights") -> None:
    for field in BVT_V32_PERSISTENT_TENSOR_FIELDS:
        record_numeric_tensor(getattr(weights, field))


@dataclass(frozen=True)
class BVTv32MoEWeights:
    """Stock-Flare-compatible Zero-SMEM BVT v3.2 routed MoE weight container."""

    # W1: [I, H] for clamped_relu2, or [2*I, H] for silu
    w1_codes: Any              # uint8[total_w1_bytes] (64B-aligned per expert, 0 pad)
    w1_expert_offsets: Any     # int64[E]
    w1_expert_rates: Any       # uint8[E] in 0..8
    w1_row_scales: Any         # float16[E, fc1_out]
    w1_sfb_delta: Any          # uint8[E * (fc1_out//16) * (hidden_in//128) * 16]

    # W2: [H, I] (pre-fused H512 @ W2 when w2_output_h512_fused=True)
    w2_codes: Any              # uint8[total_w2_bytes] (64B-aligned per expert, 0 pad)
    w2_expert_offsets: Any     # int64[E]
    w2_expert_rates: Any       # uint8[E] in 0..8
    w2_row_scales: Any         # float16[E, hidden_in]
    w2_sfb_delta: Any          # uint8[E * (hidden_in//16) * (intermediate//128) * 16]

    num_experts: int
    hidden_in: int
    fc1_out: int
    intermediate: int
    activation: str = "silu"
    clamp_scale: float = 10.0
    apply_h128_in: bool = True
    apply_h128_mid: bool = True
    w2_output_h512_fused: bool = True

    @property
    def plan(self) -> Any:
        return self

    def __post_init__(self) -> None:
        if self.activation not in ("clamped_relu2", "silu"):
            raise ValueError(f"Unsupported BVT v3.2 activation: {self.activation!r}")
        expected_fc1 = self.intermediate if self.activation == "clamped_relu2" else (2 * self.intermediate)
        if self.fc1_out != expected_fc1:
            raise ValueError(f"fc1_out={self.fc1_out} != expected {expected_fc1} for {self.activation!r}")
        if self.hidden_in <= 0 or (self.hidden_in % 128) != 0:
            raise ValueError(f"hidden_in={self.hidden_in} must be a positive multiple of 128")
        if self.intermediate <= 0 or (self.intermediate % 128) != 0:
            raise ValueError(f"intermediate={self.intermediate} must be a positive multiple of 128")
        if (self.fc1_out % 16) != 0:
            raise ValueError(f"fc1_out={self.fc1_out} must be a multiple of 16")
        if _tensor_shape(self.w1_row_scales) != (self.num_experts, self.fc1_out):
            raise ValueError(f"w1_row_scales shape {_tensor_shape(self.w1_row_scales)} mismatch")
        if _tensor_shape(self.w2_row_scales) != (self.num_experts, self.hidden_in):
            raise ValueError(f"w2_row_scales shape {_tensor_shape(self.w2_row_scales)} mismatch")

        for off_name, r_name, codes_name, d2_name, n_out, k_in in (
            ("w1_expert_offsets", "w1_expert_rates", "w1_codes", "w1_sfb_delta", self.fc1_out, self.hidden_in),
            ("w2_expert_offsets", "w2_expert_rates", "w2_codes", "w2_sfb_delta", self.hidden_in, self.intermediate),
        ):
            offs = _to_numpy(getattr(self, off_name))
            rates = _to_numpy(getattr(self, r_name))
            c_bytes = _tensor_nbytes(getattr(self, codes_name))
            d2_bytes = _tensor_nbytes(getattr(self, d2_name))
            if offs.shape != (self.num_experts,) or rates.shape != (self.num_experts,):
                raise ValueError(f"{off_name}/{r_name} shape mismatch vs num_experts={self.num_experts}")
            if np.any((offs % 64) != 0):
                raise ValueError(f"{off_name} must be 64-byte aligned for every expert")
            if np.any(rates >= NUM_BVT32_RATES):
                raise ValueError(f"{r_name} contains invalid rate IDs outside 0..{NUM_BVT32_RATES - 1}")
            expected_bytes = sum(expert_code_bytes_v32(int(r), n_out, k_in) for r in rates)
            if c_bytes != expected_bytes:
                raise ValueError(f"{codes_name} length {c_bytes} != exact {expected_bytes}")
            expected_d2 = self.num_experts * expert_sfb_delta_bytes_v32(n_out, k_in)
            if d2_bytes not in (1, expected_d2):
                raise ValueError(f"{d2_name} length {d2_bytes} != exact {expected_d2} (or 1-byte sfb=127 dummy)")

        record_bvt_v32_expert_tensors(self)

    @property
    def act_type(self) -> int:
        return 0 if self.activation == "clamped_relu2" else 1

    @property
    def device(self) -> Any:
        return self.w1_codes.device if (_HAS_TORCH and isinstance(self.w1_codes, torch.Tensor)) else "cpu"

    @property
    def total_weights(self) -> int:
        return int(self.num_experts) * (
            int(self.fc1_out) * int(self.hidden_in) + int(self.hidden_in) * int(self.intermediate)
        )

    @property
    def has_delta2(self) -> bool:
        return _tensor_nbytes(self.w1_sfb_delta) > 1 or _tensor_nbytes(self.w2_sfb_delta) > 1

    @property
    def ue8m0_bits(self) -> int:
        return 2 if self.has_delta2 else 0

    def persistent_tensors(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in BVT_V32_PERSISTENT_TENSOR_FIELDS}

    @property
    def nbytes(self) -> int:
        return sum(_tensor_nbytes(t) for t in self.persistent_tensors().values())

    @property
    def bpw(self) -> float:
        return (8.0 * float(self.nbytes)) / float(self.total_weights)

    def uniform_code_views(self) -> tuple[Any, Any]:
        return _narrow_view_1(self.w1_codes), _narrow_view_1(self.w2_codes)

    def byte_accounting(self) -> dict[str, Any]:
        code_b = _tensor_nbytes(self.w1_codes) + _tensor_nbytes(self.w2_codes)
        d2_raw_b = _tensor_nbytes(self.w1_sfb_delta) + _tensor_nbytes(self.w2_sfb_delta)
        d2_b = d2_raw_b if self.has_delta2 else 0
        scale_b = _tensor_nbytes(self.w1_row_scales) + _tensor_nbytes(self.w2_row_scales)
        off_b = _tensor_nbytes(self.w1_expert_offsets) + _tensor_nbytes(self.w2_expert_offsets)
        rate_b = _tensor_nbytes(self.w1_expert_rates) + _tensor_nbytes(self.w2_expert_rates)
        total_b = code_b + d2_b + scale_b + off_b + rate_b
        return {
            "scale_mode": "s0_delta2" if self.has_delta2 else "s0_only",
            "sfb_delta_bits": 2 if self.has_delta2 else 0,
            "block8_actorder": False,
            "payload_bytes": code_b,
            "sfb_delta_bytes": d2_b,
            "align_pad_bytes": 0,
            "row_scale_bytes": scale_b,
            "offsets_bytes": off_b,
            "rates_bytes": rate_b,
            "total_resident_bytes": total_b,
            "total_weights": self.total_weights,
            "code_bpw": round(8.0 * code_b / self.total_weights, 6),
            "sfb_delta_bpw": round(8.0 * d2_b / self.total_weights, 6),
            "effective_bpw": round(8.0 * total_b / self.total_weights, 6),
            "w2_output_h512_fused": self.w2_output_h512_fused,
        }


def make_bvt_v32_moe_weights(
    *,
    w1_slabs: Sequence[np.ndarray],
    w1_sfb_deltas: Sequence[np.ndarray] | None,
    w1_row_scales: np.ndarray,
    w1_rate_ids: Sequence[int],
    w2_slabs: Sequence[np.ndarray],
    w2_sfb_deltas: Sequence[np.ndarray] | None,
    w2_row_scales: np.ndarray,
    w2_rate_ids: Sequence[int],
    hidden_in: int,
    intermediate: int,
    activation: str = "silu",
    clamp_scale: float | None = None,
    apply_h128_in: bool = True,
    apply_h128_mid: bool = True,
    w2_output_h512_fused: bool = True,
    enable_delta2: bool = True,
    device: Any = None,
) -> BVTv32MoEWeights:
    n_exp = len(w1_slabs)
    fc1_out = intermediate if activation == "clamped_relu2" else (2 * intermediate)
    if len(w2_slabs) != n_exp or len(w1_rate_ids) != n_exp or len(w2_rate_ids) != n_exp:
        raise ValueError("Expert slab / rate list lengths must match")
    if enable_delta2 and (w1_sfb_deltas is None or w2_sfb_deltas is None or len(w1_sfb_deltas) != n_exp or len(w2_sfb_deltas) != n_exp):
        raise ValueError("Expert sfb_delta list lengths must match when enable_delta2=True")
    eff_clamp = (16.0 if activation == "clamped_relu2" else 10.0) if clamp_scale is None else float(clamp_scale)

    def _concat(slabs: Sequence[np.ndarray], d2s: Sequence[np.ndarray] | None, rids: Sequence[int], n_out: int, k_in: int):
        rates_np = np.asarray(rids, dtype=np.uint8)
        offs_np = np.empty((n_exp,), dtype=np.int64)
        cur = 0
        for e in range(n_exp):
            exp_b = expert_code_bytes_v32(int(rates_np[e]), n_out, k_in)
            arr = np.asarray(slabs[e], dtype=np.uint8).reshape(-1)
            if arr.size != exp_b:
                raise ValueError(f"Expert {e} slab bytes {arr.size} != expected {exp_b}")
            offs_np[e] = cur
            cur += exp_b
        buf = np.empty((cur,), dtype=np.uint8)
        if enable_delta2 and d2s is not None:
            d2_each = expert_sfb_delta_bytes_v32(n_out, k_in)
            d2_buf = np.empty((n_exp, d2_each), dtype=np.uint8)
            for e in range(n_exp):
                arr = np.asarray(slabs[e], dtype=np.uint8).reshape(-1)
                buf[offs_np[e] : offs_np[e] + arr.size] = arr
                d2_arr = np.asarray(d2s[e], dtype=np.uint8).reshape(-1)
                if d2_arr.size != d2_each:
                    raise ValueError(f"Expert {e} sfb_delta bytes {d2_arr.size} != expected {d2_each}")
                d2_buf[e] = d2_arr
            d2_out = np.ascontiguousarray(d2_buf.reshape(-1))
        else:
            for e in range(n_exp):
                arr = np.asarray(slabs[e], dtype=np.uint8).reshape(-1)
                buf[offs_np[e] : offs_np[e] + arr.size] = arr
            d2_out = np.zeros((1,), dtype=np.uint8)
        return buf, offs_np, rates_np, d2_out

    w1_c, w1_o, w1_r, w1_d2 = _concat(w1_slabs, w1_sfb_deltas, w1_rate_ids, fc1_out, hidden_in)
    w2_c, w2_o, w2_r, w2_d2 = _concat(w2_slabs, w2_sfb_deltas, w2_rate_ids, hidden_in, intermediate)
    w1_rs = np.ascontiguousarray(w1_row_scales, dtype=np.float16).reshape(n_exp, fc1_out)
    w2_rs = np.ascontiguousarray(w2_row_scales, dtype=np.float16).reshape(n_exp, hidden_in)

    def _conv(arr: np.ndarray) -> Any:
        if device is not None and _HAS_TORCH:
            return torch.from_numpy(arr).to(device=device)
        return arr

    return BVTv32MoEWeights(
        w1_codes=_conv(w1_c),
        w1_expert_offsets=_conv(w1_o),
        w1_expert_rates=_conv(w1_r),
        w1_row_scales=_conv(w1_rs),
        w1_sfb_delta=_conv(w1_d2),
        w2_codes=_conv(w2_c),
        w2_expert_offsets=_conv(w2_o),
        w2_expert_rates=_conv(w2_r),
        w2_row_scales=_conv(w2_rs),
        w2_sfb_delta=_conv(w2_d2),
        num_experts=n_exp,
        hidden_in=int(hidden_in),
        fc1_out=int(fc1_out),
        intermediate=int(intermediate),
        activation=str(activation),
        clamp_scale=eff_clamp,
        apply_h128_in=bool(apply_h128_in),
        apply_h128_mid=bool(apply_h128_mid),
        w2_output_h512_fused=bool(w2_output_h512_fused),
    )


def save_bvt_v32_layer_dir(
    weights: BVTv32MoEWeights,
    out_dir: str | Path,
    layer_idx: int,
    *,
    rank: int | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    from safetensors.numpy import save_file

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    stem = f"layer_{int(layer_idx):02d}" if rank is None else f"layer_{int(layer_idx):02d}_r{int(rank)}"
    st_path = out_path / f"{stem}.safetensors"
    meta_path = out_path / f"{stem}.json"

    tensors_np: dict[str, np.ndarray] = {}
    tensor_sha256: dict[str, str] = {}
    for name in BVT_V32_PERSISTENT_TENSOR_FIELDS:
        arr = np.ascontiguousarray(_to_numpy(getattr(weights, name)))
        tensors_np[name] = arr
        tensor_sha256[name] = hashlib.sha256(arr.tobytes()).hexdigest()

    save_file(tensors_np, str(st_path))
    meta = {
        "format": "bvt_v32",
        "version": "3.2",
        "layer": int(layer_idx),
        "rank": None if rank is None else int(rank),
        "num_experts": int(weights.num_experts),
        "hidden_in": int(weights.hidden_in),
        "fc1_out": int(weights.fc1_out),
        "intermediate": int(weights.intermediate),
        "activation": str(weights.activation),
        "clamp_scale": float(weights.clamp_scale),
        "apply_h128_in": bool(weights.apply_h128_in),
        "apply_h128_mid": bool(weights.apply_h128_mid),
        "w2_output_h512_fused": bool(weights.w2_output_h512_fused),
        "byte_ledger": weights.byte_accounting(),
        "tensor_sha256": tensor_sha256,
        "safetensors_sha256": hashlib.sha256(st_path.read_bytes()).hexdigest(),
    }
    if extra_meta:
        meta["extra"] = extra_meta
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return st_path, meta_path


def detect_bvt_v32_shard_dir(shards_dir: str | Path) -> bool:
    p = Path(shards_dir)
    if not p.is_dir():
        return False
    for jf in sorted(p.glob("layer_*.json")):
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
            return d.get("format") == "bvt_v32"
        except Exception:
            continue
    return False


def load_bvt_v32_layer_from_dir(
    shards_dir: str | Path,
    layer_idx: int | None = None,
    *,
    layer_index: int | None = None,
    rank: int | None = None,
    tp_rank: int | None = None,
    tp_size: int | None = None,
    device: Any = None,
    allocate: Any = None,
    stem_prefix: str = "layer",
    use_torch: bool = True,
    verify_sha256: bool = False,
) -> BVTv32MoEWeights:
    from safetensors import safe_open

    eff_layer = layer_index if layer_idx is None else layer_idx
    if eff_layer is None:
        raise ValueError("load_bvt_v32_layer_from_dir requires layer_idx or layer_index")
    eff_rank = tp_rank if rank is None else rank
    if tp_size is not None and int(tp_size) == 1:
        eff_rank = None

    base = Path(shards_dir)
    candidates = (
        [f"{stem_prefix}_{int(eff_layer):02d}_r{int(eff_rank)}", f"{stem_prefix}_{int(eff_layer):02d}"]
        if eff_rank is not None
        else [f"{stem_prefix}_{int(eff_layer):02d}", f"{stem_prefix}_{int(eff_layer):02d}_r0"]
    )
    stem = None
    for c in candidates:
        if (base / f"{c}.safetensors").is_file() and (base / f"{c}.json").is_file():
            stem = c
            break
    if stem is None:
        raise FileNotFoundError(f"BVT v3.2 shard not found in {base} for layer={eff_layer} rank={eff_rank}")

    st_path = base / f"{stem}.safetensors"
    meta_path = base / f"{stem}.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("format") != "bvt_v32":
        raise ValueError(f"Expected format='bvt_v32' in {meta_path}, got {meta.get('format')!r}")

    if verify_sha256 and "safetensors_sha256" in meta:
        got = hashlib.sha256(st_path.read_bytes()).hexdigest()
        if got != meta["safetensors_sha256"]:
            raise ValueError(f"SHA-256 mismatch on {st_path}: expected {meta['safetensors_sha256']}, got {got}")

    use_pt = bool(use_torch and _HAS_TORCH and device is not None)
    loaded: dict[str, Any] = {}
    with safe_open(str(st_path), framework="pt" if use_pt else "numpy", device="cpu") as f:
        for name in BVT_V32_PERSISTENT_TENSOR_FIELDS:
            t = f.get_tensor(name)
            if use_pt:
                if allocate is not None:
                    dst = allocate(tuple(t.shape), dtype=t.dtype, device=device)
                    dst.copy_(t)
                    loaded[name] = dst
                else:
                    loaded[name] = t.to(device=device, non_blocking=False)
            else:
                loaded[name] = np.ascontiguousarray(t)

    return BVTv32MoEWeights(
        w1_codes=loaded["w1_codes"],
        w1_expert_offsets=loaded["w1_expert_offsets"],
        w1_expert_rates=loaded["w1_expert_rates"],
        w1_row_scales=loaded["w1_row_scales"],
        w1_sfb_delta=loaded["w1_sfb_delta"],
        w2_codes=loaded["w2_codes"],
        w2_expert_offsets=loaded["w2_expert_offsets"],
        w2_expert_rates=loaded["w2_expert_rates"],
        w2_row_scales=loaded["w2_row_scales"],
        w2_sfb_delta=loaded["w2_sfb_delta"],
        num_experts=int(meta["num_experts"]),
        hidden_in=int(meta["hidden_in"]),
        fc1_out=int(meta["fc1_out"]),
        intermediate=int(meta["intermediate"]),
        activation=str(meta["activation"]),
        clamp_scale=float(meta.get("clamp_scale", 16.0 if meta["activation"] == "clamped_relu2" else 10.0)),
        apply_h128_in=bool(meta.get("apply_h128_in", True)),
        apply_h128_mid=bool(meta.get("apply_h128_mid", True)),
        w2_output_h512_fused=bool(meta.get("w2_output_h512_fused", True)),
    )
