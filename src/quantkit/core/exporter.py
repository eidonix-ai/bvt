# SPDX-License-Identifier: Apache-2.0
"""Canonical Standalone HF / FLARE Checkpoint Exporter for QuantKit.

Upgrades legacy `scripts/pack_hf_bvt_checkpoint.py` with:
  - Protocol-agnostic `adapter.is_replaced_weight_key` predicate (strips raw weights AND orphaned
    base `weight_scale_inv` / fused expert keys cleanly — zero shadowed keys).
  - Mandatory `byte_ledger` accounting for every kept, repacked, replaced, and quantized tensor.
  - Zero legacy `"pair_msb"` fallback (fails closed if any shard omits explicit frozen ABI fields).
  - Emits ALL frozen protocol ABI fields into `config.json["quantization_config"]` and `bvt_manifest.json`.
  - Runs fail-closed Gate-3 verification before writing `SHA256SUMS.txt`.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from safetensors import safe_open
from safetensors.torch import save_file as st_save_file_pt

from .gates import verify_gate3_export
from .protocol import QuantProtocol
from .types import ModelSpec, QuantizedLayerArtifact

COPY_CONFIG_PATTERNS: Tuple[str, ...] = (
    "params.json",
    "tekken.json",
    "tokenizer*.json",
    "tokenizer*.model",
    "vocab.*",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template*",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "image_processor_config.json",
    "configuration_*.py",
    "modeling_*.py",
    "tokenization_*.py",
    "LICENSE*",
    "NOTICE*",
)


@dataclass
class ByteLedger:
    """Explicit tensor & byte audit ledger preventing shadowed keys or silent truncation."""

    kept_pure_shards: int = 0
    repacked_non_expert_shards: int = 0
    replaced_base_keys: int = 0
    replaced_base_bytes: int = 0
    kept_non_expert_keys: int = 0
    kept_non_expert_bytes: int = 0
    quantized_keys: int = 0
    quantized_bytes: int = 0
    total_output_bytes: int = 0
    replaced_sample_keys: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kept_pure_shards": self.kept_pure_shards,
            "repacked_non_expert_shards": self.repacked_non_expert_shards,
            "replaced_base_keys": self.replaced_base_keys,
            "replaced_base_bytes": self.replaced_base_bytes,
            "kept_non_expert_keys": self.kept_non_expert_keys,
            "kept_non_expert_bytes": self.kept_non_expert_bytes,
            "quantized_keys": self.quantized_keys,
            "quantized_bytes": self.quantized_bytes,
            "total_output_bytes": self.total_output_bytes,
            "replaced_sample_keys": self.replaced_sample_keys[:10],
        }


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _read_header(st_path: Path) -> Dict[str, Any]:
    with st_path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        return json.loads(f.read(n).decode("utf-8"))


def _tensor_nbytes(hdr: Mapping[str, Any], key: str) -> int:
    lo, hi = hdr[key]["data_offsets"]
    return int(hi - lo)


def load_base_weight_map(base_model_dir: Path) -> Dict[str, str]:
    for idx_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        p = base_model_dir / idx_name
        if p.is_file():
            return dict(json.loads(p.read_text(encoding="utf-8"))["weight_map"])
    single = base_model_dir / "model.safetensors"
    if single.is_file():
        hdr = _read_header(single)
        return {k: "model.safetensors" for k in hdr if k != "__metadata__"}
    raise FileNotFoundError(f"No safetensors index or model.safetensors found in {base_model_dir}")


def export_standalone_checkpoint(
    *,
    base_model_dir: Path,
    layer_artifacts: Sequence[QuantizedLayerArtifact],
    out_dir: Path,
    model_spec: ModelSpec,
    is_replaced_key_fn: Callable[[str, set[int], ModelSpec], bool],
    protocol: QuantProtocol,
    alloc_summary: Mapping[str, Any],
    options: Mapping[str, Any],
    max_repack_shard_gb: float = 4.5,
    hardlink_pure_shards: bool = False,
    write_sha256sums: bool = True,
) -> Dict[str, Any]:
    """Export standalone HF safetensors checkpoint with byte_ledger + fail-closed Gate 3."""
    base_model_dir = Path(base_model_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Remove any stale .safetensors in out_dir so Gate 3 bijection cannot be poisoned
    for stale in out_dir.glob("*.safetensors"):
        stale.unlink()

    base_wm = load_base_weight_map(base_model_dir)
    encoded_layers = sorted({int(a.layer_idx) for a in layer_artifacts})
    enc_set = set(encoded_layers)
    ledger = ByteLedger()

    by_base_file: Dict[str, List[str]] = {}
    for k, fname in base_wm.items():
        by_base_file.setdefault(fname, []).append(k)

    weight_map: Dict[str, str] = {}
    repack_queue: List[Tuple[Path, str, int]] = []

    # 1. Partition base shards into pure non-expert (preserved byte-exact) vs mixed (repacked without replaced keys)
    for fname in sorted(by_base_file.keys()):
        src_p = base_model_dir / fname
        hdr = _read_header(src_p)
        keys = by_base_file[fname]
        replaced = [k for k in keys if is_replaced_key_fn(k, enc_set, model_spec)]
        kept = [k for k in keys if k not in set(replaced)]

        for k in replaced:
            ledger.replaced_base_keys += 1
            ledger.replaced_base_bytes += _tensor_nbytes(hdr, k)
            if len(ledger.replaced_sample_keys) < 10:
                ledger.replaced_sample_keys.append(k)

        if not replaced:
            dst_p = out_dir / fname
            if hardlink_pure_shards:
                os.link(src_p, dst_p)
            else:
                shutil.copy2(src_p, dst_p)
            ledger.kept_pure_shards += 1
            for k in kept:
                nb = _tensor_nbytes(hdr, k)
                weight_map[k] = fname
                ledger.kept_non_expert_keys += 1
                ledger.kept_non_expert_bytes += nb
        else:
            for k in kept:
                repack_queue.append((src_p, k, _tensor_nbytes(hdr, k)))

    # 2. Repack non-expert tensors from mixed base shards cleanly
    max_bytes = int(max_repack_shard_gb * (1024 ** 3))
    cur_tensors: Dict[str, Any] = {}
    cur_bytes = 0
    repack_idx = 0

    def _flush_repack() -> None:
        nonlocal cur_tensors, cur_bytes, repack_idx
        if not cur_tensors:
            return
        repack_idx += 1
        out_name = f"non_expert_repacked_{repack_idx:04d}.safetensors"
        tmp_p = out_dir / f".tmp_{out_name}.{os.getpid()}"
        st_save_file_pt(cur_tensors, str(tmp_p))
        os.replace(tmp_p, out_dir / out_name)
        for k in cur_tensors:
            weight_map[k] = out_name
        ledger.repacked_non_expert_shards += 1
        cur_tensors = {}
        cur_bytes = 0

    by_src_repack: Dict[Path, List[Tuple[str, int]]] = {}
    for src_p, k, nb in repack_queue:
        by_src_repack.setdefault(src_p, []).append((k, nb))

    for src_p, items in by_src_repack.items():
        with safe_open(str(src_p), framework="pt", device="cpu") as f:
            for k, nb in items:
                if cur_tensors and cur_bytes + nb > max_bytes:
                    _flush_repack()
                cur_tensors[k] = f.get_tensor(k)
                cur_bytes += nb
                ledger.kept_non_expert_keys += 1
                ledger.kept_non_expert_bytes += nb
    _flush_repack()

    # 3. Copy/index quantized protocol layer shards with full ABI metadata
    manifest_shards: List[Dict[str, Any]] = []
    shard_meta_pairs: List[Tuple[Path, Path]] = []
    for art in sorted(layer_artifacts, key=lambda a: a.layer_idx):
        for st_p, meta_p in zip(art.shard_paths, art.meta_paths):
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            out_name = f"{protocol.name}_{st_p.name}"
            dst_st = out_dir / out_name
            shutil.copy2(st_p, dst_st)
            hdr = _read_header(dst_st)
            key_mapping: Dict[str, str] = {}
            for k in hdr:
                if k == "__metadata__":
                    continue
                if k in weight_map:
                    raise RuntimeError(f"Duplicate tensor key collision during export: {k!r}")
                weight_map[k] = out_name
                key_mapping[k] = k
                nb = _tensor_nbytes(hdr, k)
                ledger.quantized_keys += 1
                ledger.quantized_bytes += nb
            shard_meta_pairs.append((dst_st, meta_p))
            manifest_shards.append(
                {
                    "layer": int(art.layer_idx),
                    "rank": int(meta.get("tp_rank", 0)),
                    "file": out_name,
                    "key_mapping": key_mapping,
                    "meta": meta,
                }
            )

    ledger.total_output_bytes = ledger.kept_non_expert_bytes + ledger.quantized_bytes

    # 4. Write standard HF model.safetensors.index.json
    compat = protocol.runtime_compatibility(options)
    index_payload = {
        "metadata": {
            "total_size": ledger.total_output_bytes,
            "quant_method": compat.hf_quant_method,
            "protocol": protocol.name,
            "abi_version": protocol.abi_version,
        },
        "weight_map": dict(sorted(weight_map.items())),
    }
    index_text = json.dumps(index_payload, indent=2) + "\n"
    (out_dir / "model.safetensors.index.json").write_text(index_text, encoding="utf-8")
    if (base_model_dir / "consolidated.safetensors.index.json").is_file():
        (out_dir / "consolidated.safetensors.index.json").write_text(index_text, encoding="utf-8")

    # 5. Copy tokenizer/processor/license files & write augmented config.json + manifest
    for pat in COPY_CONFIG_PATTERNS:
        for src in sorted(base_model_dir.glob(pat)):
            if src.is_file() and src.name != "config.json":
                shutil.copy2(src, out_dir / src.name)

    cfg_path = base_model_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    qcfg = protocol.quantization_config_dict(layer_artifacts, alloc_summary, model_spec, options)
    cfg["quantization_config"] = qcfg
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    manifest_name = str(qcfg.get("bvt_manifest") or f"{protocol.name}_manifest.json")
    manifest_payload = {
        "schema": "quantkit.manifest.v1",
        "protocol": protocol.name,
        "abi_version": protocol.abi_version,
        "quantization_config": qcfg,
        "byte_ledger": ledger.to_dict(),
        "shards": manifest_shards,
    }
    (out_dir / manifest_name).write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

    # 6. Mandatory fail-closed Gate-3 export verification
    gate3_report = verify_gate3_export(
        out_dir=out_dir,
        encoded_layers=encoded_layers,
        model_spec=model_spec,
        is_replaced_key_fn=is_replaced_key_fn,
        protocol=protocol,
        shard_meta_pairs=shard_meta_pairs,
        options=options,
    )

    if write_sha256sums:
        files = sorted(
            p.relative_to(out_dir).as_posix()
            for p in out_dir.rglob("*")
            if p.is_file() and p.name != "SHA256SUMS.txt"
        )
        lines = [f"{sha256_file(out_dir / f)}  {f}" for f in files]
        (out_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "out_dir": str(out_dir),
        "byte_ledger": ledger.to_dict(),
        "gate3": gate3_report,
        "manifest": manifest_name,
    }
