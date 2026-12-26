#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pack a standalone, engine-agnostic Hugging Face safetensors checkpoint for BVT MoE models.

Combines:
  1. Non-expert weights from a base HF checkpoint (dense FFN, attention/MLA, norms,
     embeddings, LM head, shared experts, vision/aligner, and host-offloaded Engram
     tables—preserving untouched pure non-expert shards without re-encoding).
  2. Quantized BVT MoE expert shards (`layer_{L:02d}_r{rank}.{safetensors,json}` from
     `bvt_v31`, `bvt_v32`, or future `bvt_v33` codecs), indexed directly inside the
     standard Hugging Face `model.safetensors.index.json`.
  3. Standard HF `config.json` augmented with a self-describing `quantization_config`
     (`"quant_method": "bvt"`), tokenizer/processor configs, `bvt_manifest.json`,
     optional `allocation_qc.json`, and `SHA256SUMS.txt`.

Because the resulting directory is a standard standalone Hugging Face safetensors
checkpoint (not a runtime-locked compiled binary), it can be:
  - Pulled once on any Blackwell node or high-bandwidth cloud host to compile/sign
    fresh FLARE cores (`@gb202`, `@gb10`, `TP2`, `DCP2`) as upstream runtimes evolve.
  - Consumed by future vLLM / SGLang `flashinfer` BVT quantization plugins.
  - Unpacked cleanly into a `--bvt-experts-dir` view via `--unpack-bvt-dir` with zero
    re-encoding for immediate compatibility with existing FLARE export CLIs.
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if _REPO_SRC.is_dir() and str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file as st_save_file

try:
    import torch
    from safetensors.torch import save_file as st_save_file_pt
except ImportError:  # pragma: no cover
    torch = None
    st_save_file_pt = None

DEFAULT_ROUTED_EXPERT_REGEX = r"(?:^|\.)experts\.\d+\."
BVT_SHARD_RE = re.compile(r"^layer_(\d+)_r(\d+)\.safetensors$")

# Base-checkpoint non-weight files to carry over into the standalone HF repo.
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


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _detect_layer_prefix(weight_map: Mapping[str, str], routed_re: Optional[re.Pattern[str]] = None) -> str:
    """Detect HF layer prefix (e.g. `model.language_model.layers.`, `model.layers.`, `layers.`)."""
    pat = re.compile(r"^(.*?(?:^|\.)layers\.)\d+\.")
    if routed_re is not None:
        for k in weight_map:
            if routed_re.search(k):
                m = pat.match(k)
                if m:
                    return m.group(1)
    for k in weight_map:
        m = pat.match(k)
        if m:
            return m.group(1)
    return "model.layers."


def _detect_mlp_attr(weight_map: Mapping[str, str], routed_re: re.Pattern[str]) -> str:
    """Detect whether MoE blocks live under `.ffn.`, `.mlp.`, `.block_sparse_moe.`, or directly under `layers.L.`."""
    for k in weight_map:
        if routed_re.search(k):
            for cand in (".ffn.", ".mlp.", ".block_sparse_moe."):
                if cand in k:
                    return cand.strip(".")
            if re.search(r"(?:^|\.)layers\.\d+\.experts\.", k):
                return ""
    return "mlp"


def discover_bvt_shards(bvt_shards_dir: Path) -> List[Tuple[int, int, Path, Path]]:
    """Return sorted list of `(layer, rank, safetensors_path, json_path)`."""
    found: List[Tuple[int, int, Path, Path]] = []
    for st_path in sorted(bvt_shards_dir.iterdir()):
        m = BVT_SHARD_RE.match(st_path.name)
        if not m:
            continue
        li, rank = int(m.group(1)), int(m.group(2))
        meta_path = st_path.with_suffix(".json")
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing BVT shard metadata JSON: {meta_path}")
        found.append((li, rank, st_path, meta_path))
    if not found:
        raise FileNotFoundError(f"No `layer_XX_rY.safetensors` shards found in {bvt_shards_dir}")
    found.sort(key=lambda t: (t[0], t[1]))
    return found


def load_base_index(base_model_dir: Path) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Load `model.safetensors.index.json` / `consolidated.safetensors.index.json` (or synthesize for single-file repos)."""
    for idx_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        idx_path = base_model_dir / idx_name
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            return dict(idx["weight_map"]), dict(idx.get("metadata", {}))
    single = base_model_dir / "model.safetensors"
    if single.is_file():
        with safe_open(str(single), framework="numpy") as f:
            wm = {k: "model.safetensors" for k in f.keys()}
        return wm, {}
    raise FileNotFoundError(
        f"Neither model.safetensors.index.json, consolidated.safetensors.index.json, "
        f"nor model.safetensors found in {base_model_dir}"
    )


_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _is_replaced_routed_key(
    key: str,
    routed_re: re.Pattern[str],
    encoded_layers: Sequence[int],
) -> bool:
    """Return True iff `key` is a routed expert tensor belonging to one of the encoded BVT layers.

    Explicitly preserves auxiliary expert blocks such as `mtp_layers.0.experts.*` or any
    layer not present in `encoded_layers`.
    """
    if not routed_re.search(key):
        return False
    m = _LAYER_IDX_RE.search(key)
    if m is None:
        return False
    return int(m.group(1)) in set(encoded_layers)


def _safetensors_tensor_bytes(st_path: Path, keys: Iterable[str]) -> int:
    total = 0
    with safe_open(str(st_path), framework="numpy") as f:
        for k in keys:
            sl = f.get_slice(k)
            shape = sl.get_shape()
            # Read 1-element dtype size cleanly via header/metadata fallback
            arr_dtype = f.get_tensor(k).dtype if len(shape) == 0 else None
            if arr_dtype is not None:
                total += int(arr_dtype.itemsize)
            else:
                # Inspect raw JSON header once outside loop when needed; here use header helper
                total += 0
    return total


def _read_safetensors_header(st_path: Path) -> Dict[str, Any]:
    with st_path.open("rb") as f:
        header_len = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(header_len).decode("utf-8"))
    return header


def _header_tensor_nbytes(header: Mapping[str, Any], key: str) -> int:
    lo, hi = header[key]["data_offsets"]
    return int(hi - lo)


def plan_standalone_checkpoint(
    *,
    base_model_dir: Path,
    bvt_shards_dir: Path,
    routed_expert_regex: str = DEFAULT_ROUTED_EXPERT_REGEX,
    bvt_key_template: Optional[str] = None,
) -> Dict[str, Any]:
    """Inspect base checkpoint + BVT shards and return an exact fail-closed packing plan."""
    routed_re = re.compile(routed_expert_regex)
    base_wm, _ = load_base_index(base_model_dir)
    bvt_shards = discover_bvt_shards(bvt_shards_dir)

    layers = sorted({li for li, _, _, _ in bvt_shards})
    ranks = sorted({rk for _, rk, _, _ in bvt_shards})
    tp_degree = len(ranks)
    expected_pairs = {(li, rk) for li in layers for rk in ranks}
    actual_pairs = {(li, rk) for li, rk, _, _ in bvt_shards}
    if expected_pairs != actual_pairs:
        missing = sorted(expected_pairs - actual_pairs)
        raise ValueError(f"Incomplete BVT shard grid; missing (layer, rank) pairs: {missing[:10]}")

    layer_prefix = _detect_layer_prefix(base_wm, routed_re)
    mlp_attr = _detect_mlp_attr(base_wm, routed_re)
    if bvt_key_template is None:
        mid = f"{mlp_attr}." if mlp_attr else ""
        bvt_key_template = f"{layer_prefix}{{layer}}.{mid}bvt_tp{{tp}}_r{{rank}}.{{tensor}}"

    # Partition base keys into replaced routed experts (encoded layers only) vs preserved non-expert tensors
    routed_keys: List[str] = []
    non_expert_keys: List[str] = []
    for k in base_wm:
        if _is_replaced_routed_key(k, routed_re, layers):
            routed_keys.append(k)
        else:
            non_expert_keys.append(k)

    if not routed_keys:
        raise ValueError(
            f"routed_expert_regex={routed_expert_regex!r} matched 0 keys for encoded layers {layers[:5]}.. in {base_model_dir}. "
            "Refusing to pack without verifying which routed expert tensors are replaced."
        )

    # Classify base shards into pure non-expert (passthrough) vs mixed (repack non-expert keys)
    shard_to_non_exp: Dict[str, List[str]] = {}
    shard_has_routed: Dict[str, bool] = {}
    for k, sh in base_wm.items():
        if _is_replaced_routed_key(k, routed_re, layers):
            shard_has_routed[sh] = True
        else:
            shard_to_non_exp.setdefault(sh, []).append(k)

    pure_non_expert_shards = sorted(sh for sh in shard_to_non_exp if not shard_has_routed.get(sh, False))
    mixed_shards = sorted(sh for sh in shard_to_non_exp if shard_has_routed.get(sh, False))

    # Exact byte accounting via safetensors headers (instant, zero tensor loads!)
    pure_bytes = sum((base_model_dir / sh).stat().st_size for sh in pure_non_expert_shards)
    mixed_non_expert_bytes = 0
    for sh in mixed_shards:
        hdr = _read_safetensors_header(base_model_dir / sh)
        for k in shard_to_non_exp[sh]:
            mixed_non_expert_bytes += _header_tensor_nbytes(hdr, k)

    bvt_total_bytes = 0
    bvt_total_weights = 0
    bvt_resident_bytes = 0
    first_meta: Optional[Dict[str, Any]] = None
    for li, rk, st_p, meta_p in bvt_shards:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if first_meta is None:
            first_meta = meta
        bvt_total_bytes += st_p.stat().st_size
        ledger = meta.get("byte_ledger", {})
        bvt_total_weights += int(ledger.get("total_weights", 0))
        bvt_resident_bytes += int(ledger.get("total_resident_bytes", 0))

    effective_bpw = (8.0 * bvt_resident_bytes / bvt_total_weights) if bvt_total_weights > 0 else None

    return {
        "base_model_dir": str(base_model_dir),
        "bvt_shards_dir": str(bvt_shards_dir),
        "routed_expert_regex": routed_expert_regex,
        "bvt_key_template": bvt_key_template,
        "base_total_keys": len(base_wm),
        "replaced_routed_keys": len(routed_keys),
        "preserved_non_expert_keys": len(non_expert_keys),
        "pure_non_expert_shards": pure_non_expert_shards,
        "mixed_shards": mixed_shards,
        "pure_non_expert_bytes": pure_bytes,
        "mixed_non_expert_bytes": mixed_non_expert_bytes,
        "bvt_shard_count": len(bvt_shards),
        "bvt_total_bytes": bvt_total_bytes,
        "estimated_output_bytes": pure_bytes + mixed_non_expert_bytes + bvt_total_bytes,
        "tp_degree": tp_degree,
        "layers": layers,
        "ranks": ranks,
        "format": first_meta.get("format", "bvt_v32") if first_meta else "bvt_v32",
        "version": first_meta.get("version", "3.2") if first_meta else "3.2",
        "effective_bpw": round(effective_bpw, 6) if effective_bpw is not None else None,
        "first_shard_meta": first_meta,
    }


def pack_standalone_checkpoint(
    *,
    base_model_dir: Path,
    bvt_shards_dir: Path,
    out_dir: Path,
    routed_expert_regex: str = DEFAULT_ROUTED_EXPERT_REGEX,
    bvt_key_template: Optional[str] = None,
    max_shard_gb: float = 4.5,
    hardlink_pure_shards: bool = False,
    allocation_qc_path: Optional[Path] = None,
    write_sha256sums: bool = True,
) -> Dict[str, Any]:
    """Assemble a complete standalone Hugging Face BVT safetensors checkpoint."""
    plan = plan_standalone_checkpoint(
        base_model_dir=base_model_dir,
        bvt_shards_dir=bvt_shards_dir,
        routed_expert_regex=routed_expert_regex,
        bvt_key_template=bvt_key_template,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    routed_re = re.compile(routed_expert_regex)
    base_wm, _ = load_base_index(base_model_dir)
    bvt_shards = discover_bvt_shards(bvt_shards_dir)
    tp_degree = int(plan["tp_degree"])
    key_tmpl = str(plan["bvt_key_template"])

    weight_map: Dict[str, str] = {}
    total_tensor_bytes = 0

    # 1. Pure non-expert shards (e.g., Engram, vision, embeddings): copy or hardlink unchanged
    encoded_layers = plan["layers"]
    shard_to_non_exp: Dict[str, List[str]] = {}
    for k, sh in base_wm.items():
        if not _is_replaced_routed_key(k, routed_re, encoded_layers):
            shard_to_non_exp.setdefault(sh, []).append(k)

    for sh in plan["pure_non_expert_shards"]:
        src = base_model_dir / sh
        dst = out_dir / sh
        if dst.exists():
            dst.unlink()
        if hardlink_pure_shards:
            try:
                os.link(src, dst)
            except OSError as exc:
                if exc.errno == errno.EXDEV:
                    shutil.copy2(src, dst)
                else:
                    raise
        else:
            shutil.copy2(src, dst)
        hdr = _read_safetensors_header(dst)
        for k in shard_to_non_exp[sh]:
            weight_map[k] = sh
            total_tensor_bytes += _header_tensor_nbytes(hdr, k)

    # 2. Mixed shards: strip routed expert keys and repack preserved non-expert tensors
    # Use PyTorch backend when available so BF16 / FP8_E4M3 / FP8_E5M2 tensors round-trip cleanly.
    use_pt = torch is not None and st_save_file_pt is not None
    max_bytes = int(max(max_shard_gb, 0.1) * (1024**3))
    cur_tensors: Dict[str, Any] = {}
    cur_bytes = 0
    repacked_files: List[Tuple[Path, List[str]]] = []

    def _flush_non_expert() -> None:
        nonlocal cur_tensors, cur_bytes
        if not cur_tensors:
            return
        idx = len(repacked_files) + 1
        tmp_name = out_dir / f"_non_expert_tmp_{idx:05d}.safetensors"
        if use_pt:
            assert st_save_file_pt is not None
            st_save_file_pt(cur_tensors, str(tmp_name))
        else:
            st_save_file(cur_tensors, str(tmp_name))
        repacked_files.append((tmp_name, list(cur_tensors.keys())))
        cur_tensors = {}
        cur_bytes = 0

    for sh in plan["mixed_shards"]:
        src = base_model_dir / sh
        keys = sorted(shard_to_non_exp[sh])
        with safe_open(str(src), framework="pt" if use_pt else "numpy") as f:
            for k in keys:
                arr = f.get_tensor(k)
                nbytes = int(arr.numel() * arr.element_size()) if use_pt else int(arr.nbytes)
                if cur_tensors and (cur_bytes + nbytes > max_bytes):
                    _flush_non_expert()
                cur_tensors[k] = arr
                cur_bytes += nbytes
                total_tensor_bytes += nbytes
    _flush_non_expert()

    n_repacked = len(repacked_files)
    for i, (tmp_p, keys) in enumerate(repacked_files, start=1):
        final_name = f"non_expert-{i:05d}-of-{n_repacked:05d}.safetensors"
        tmp_p.rename(out_dir / final_name)
        for k in keys:
            weight_map[k] = final_name

    # 3. BVT quantized MoE expert shards: write with canonical HF keys & record manifest
    # For PAIR8K (`e4m3_pair8k`), always embed and validate `codebook_lut_u16` (1D `[lut_entries]` or
    # 2D `[num_luts, lut_entries]`, zero E4M3 NaN/Inf bytes) so checkpoints are 100% self-describing
    # under the `bvt_pair_e4m3_v1` codec contract.
    first_meta_pre = plan["first_shard_meta"] or {}
    codebook_pre = first_meta_pre.get("codebook") or (
        "e4m3_pair8k" if "pair8k" in str(plan["format"]) else "e2m1"
    )
    pair8k_default_lut: Optional[np.ndarray] = None
    validate_lut_fn: Any = None
    if codebook_pre == "e4m3_pair8k":
        from trellis_residual.bvt_v33_pair8k import PAIR8K_U16, validate_codebook_lut_u16

        pair8k_default_lut = PAIR8K_U16
        validate_lut_fn = validate_codebook_lut_u16

    manifest_shards: List[Dict[str, Any]] = []
    lut_hashes_seen: List[str] = []
    first_lut_meta: Optional[Dict[str, Any]] = None
    for li, rk, st_p, meta_p in bvt_shards:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        out_name = f"bvt_layer_{li:02d}_r{rk}.safetensors"
        out_st = out_dir / out_name
        prefixed: Dict[str, np.ndarray] = {}
        key_mapping: Dict[str, str] = {}
        shard_lut_sha: Optional[str] = None
        shard_lut_meta: Optional[Dict[str, Any]] = None
        with safe_open(str(st_p), framework="numpy") as f:
            for raw_k in f.keys():
                arr = f.get_tensor(raw_k)
                out_raw_k = raw_k
                if raw_k in ("codebook_lut_u16", "pair8k_lut_u16") and validate_lut_fn is not None:
                    arr = validate_lut_fn(arr)
                    out_raw_k = "codebook_lut_u16"
                    shard_lut_sha = hashlib.sha256(arr.tobytes()).hexdigest()
                    shard_lut_meta = {
                        "tensor_name": "codebook_lut_u16",
                        "lut_entries": int(arr.shape[-1]),
                        "num_luts": 1 if arr.ndim == 1 else int(arr.shape[0]),
                        "sign_xor_mode": str((meta.get("lut") or {}).get("sign_xor_mode", "pair_msb")),
                        "sha256": shard_lut_sha,
                    }
                hf_k = key_tmpl.format(layer=li, tp=tp_degree, rank=rk, tensor=out_raw_k)
                prefixed[hf_k] = arr
                key_mapping[out_raw_k] = hf_k
                weight_map[hf_k] = out_name
                total_tensor_bytes += int(arr.nbytes)
        if pair8k_default_lut is not None and "codebook_lut_u16" not in key_mapping:
            arr = validate_lut_fn(pair8k_default_lut)
            hf_k = key_tmpl.format(layer=li, tp=tp_degree, rank=rk, tensor="codebook_lut_u16")
            prefixed[hf_k] = arr
            key_mapping["codebook_lut_u16"] = hf_k
            weight_map[hf_k] = out_name
            total_tensor_bytes += int(arr.nbytes)
            shard_lut_sha = hashlib.sha256(arr.tobytes()).hexdigest()
            shard_lut_meta = {
                "tensor_name": "codebook_lut_u16",
                "lut_entries": int(arr.shape[-1]),
                "num_luts": 1 if arr.ndim == 1 else int(arr.shape[0]),
                "sign_xor_mode": "pair_msb",
                "sha256": shard_lut_sha,
            }
        if shard_lut_sha is not None:
            lut_hashes_seen.append(shard_lut_sha)
        if shard_lut_meta is not None and first_lut_meta is None:
            first_lut_meta = dict(shard_lut_meta)
        st_save_file(prefixed, str(out_st), metadata={"bvt_layer": str(li), "bvt_rank": str(rk)})
        shard_meta_clean = {k: v for k, v in meta.items() if k != "tensor_sha256"}
        if shard_lut_sha is not None and shard_lut_meta is not None:
            shard_meta_clean["codec_contract"] = "bvt_pair_e4m3_v1"
            shard_meta_clean["lut"] = shard_lut_meta
            shard_meta_clean["pair8k_lut_sha256"] = shard_lut_sha
        manifest_shards.append(
            {
                "layer": li,
                "rank": rk,
                "file": out_name,
                "key_mapping": key_mapping,
                "meta": shard_meta_clean,
            }
        )

    unique_lut_hashes = sorted(set(lut_hashes_seen))
    checkpoint_lut_sha256: Optional[str] = (
        unique_lut_hashes[0]
        if len(unique_lut_hashes) == 1
        else ("per_shard" if len(unique_lut_hashes) > 1 else None)
    )
    checkpoint_lut_block: Optional[Dict[str, Any]] = None
    if first_lut_meta is not None and checkpoint_lut_sha256 is not None:
        checkpoint_lut_block = {**first_lut_meta, "sha256": checkpoint_lut_sha256}

    # 4. Write standard Hugging Face `model.safetensors.index.json`
    #    (plus `consolidated.safetensors.index.json` when base checkpoint uses Mistral consolidated layout)
    index_payload = {
        "metadata": {
            "total_size": total_tensor_bytes,
            "quant_method": "bvt",
            "bvt_format": plan["format"],
            "bvt_version": plan["version"],
        },
        "weight_map": dict(sorted(weight_map.items())),
    }
    index_json = json.dumps(index_payload, indent=2) + "\n"
    (out_dir / "model.safetensors.index.json").write_text(index_json, encoding="utf-8")
    if (base_model_dir / "consolidated.safetensors.index.json").is_file():
        (out_dir / "consolidated.safetensors.index.json").write_text(index_json, encoding="utf-8")

    # 5. Copy tokenizer/processor/license files & write augmented `config.json`
    for pat in COPY_CONFIG_PATTERNS:
        for src in sorted(base_model_dir.glob(pat)):
            if src.is_file() and src.name != "config.json":
                shutil.copy2(src, out_dir / src.name)

    cfg_path = base_model_dir / "config.json"
    cfg: Dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    first_meta = plan["first_shard_meta"] or {}
    codebook = first_meta.get("codebook") or ("e4m3_pair8k" if "pair8k" in str(plan["format"]) else "e2m1")
    codebook_contributors = first_meta.get("codebook_contributors") or (
        "Martin Vit (@voipmonitor) [PAIR8K & O(S) WAVA]; Derek Yates (@yatesdr / Eidonix)"
        if codebook == "e4m3_pair8k"
        else "Derek Yates (@yatesdr / Eidonix)"
    )
    cfg["quantization_config"] = {
        "quant_method": "bvt",
        "codebook": codebook,
        "codebook_contributors": codebook_contributors,
        "format": plan["format"],
        "version": plan["version"],
        "effective_bpw": plan["effective_bpw"],
        "tp_degree": tp_degree,
        "moe_layers": plan["layers"],
        "num_experts": first_meta.get("num_experts"),
        "hidden_in": first_meta.get("hidden_in"),
        "fc1_out": first_meta.get("fc1_out"),
        "intermediate": first_meta.get("intermediate"),
        "activation": first_meta.get("activation"),
        "clamp_scale": first_meta.get("clamp_scale"),
        "apply_h128_in": first_meta.get("apply_h128_in"),
        "apply_h128_mid": first_meta.get("apply_h128_mid"),
        "w2_output_h512_fused": first_meta.get("w2_output_h512_fused"),
        **({"codec_contract": "bvt_pair_e4m3_v1", "lut": checkpoint_lut_block, "pair8k_lut_tensor": "codebook_lut_u16", "pair8k_lut_sha256": checkpoint_lut_sha256} if checkpoint_lut_block else {}),
        "bvt_key_template": key_tmpl,
        "bvt_manifest": "bvt_manifest.json",
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    if allocation_qc_path and allocation_qc_path.is_file():
        shutil.copy2(allocation_qc_path, out_dir / "allocation_qc.json")

    manifest_payload = {
        "schema": "bvt_hf_standalone_v1",
        "codebook": codebook,
        "codebook_contributors": codebook_contributors,
        "format": plan["format"],
        "version": plan["version"],
        "effective_bpw": plan["effective_bpw"],
        "tp_degree": tp_degree,
        "layers": plan["layers"],
        "ranks": plan["ranks"],
        **({"codec_contract": "bvt_pair_e4m3_v1", "lut": checkpoint_lut_block, "pair8k_lut_tensor": "codebook_lut_u16", "pair8k_lut_sha256": checkpoint_lut_sha256} if checkpoint_lut_block else {}),
        "bvt_key_template": key_tmpl,
        "routed_expert_regex": routed_expert_regex,
        "shards": manifest_shards,
    }
    (out_dir / "bvt_manifest.json").write_text(
        json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8"
    )

    if write_sha256sums:
        files = sorted(
            p.relative_to(out_dir).as_posix()
            for p in out_dir.rglob("*")
            if p.is_file() and p.name != "SHA256SUMS.txt"
        )
        lines = [f"{_sha256_file(out_dir / f)}  {f}" for f in files]
        (out_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "out_dir": str(out_dir),
        "total_tensors": len(weight_map),
        "total_tensor_bytes": total_tensor_bytes,
        "pure_non_expert_shards": len(plan["pure_non_expert_shards"]),
        "repacked_non_expert_shards": n_repacked,
        "bvt_shards": len(manifest_shards),
        "effective_bpw": plan["effective_bpw"],
    }


def unpack_bvt_dir_from_hf(hf_checkpoint_dir: Path, out_bvt_dir: Path) -> Dict[str, Any]:
    """Zero-re-encode unpack of `layer_XX_rY.{safetensors,json}` for `--bvt-experts-dir` CLIs."""
    manifest_path = hf_checkpoint_dir / "bvt_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing bvt_manifest.json in {hf_checkpoint_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_bvt_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for entry in manifest["shards"]:
        li = int(entry["layer"])
        rk = int(entry["rank"])
        src_st = hf_checkpoint_dir / entry["file"]
        key_mapping: Dict[str, str] = entry["key_mapping"]
        raw_tensors: Dict[str, np.ndarray] = {}
        tensor_sha256: Dict[str, str] = {}
        with safe_open(str(src_st), framework="numpy") as f:
            for raw_k, hf_k in key_mapping.items():
                arr = f.get_tensor(hf_k)
                raw_tensors[raw_k] = arr
                tensor_sha256[raw_k] = hashlib.sha256(arr.tobytes()).hexdigest()
        dst_st = out_bvt_dir / f"layer_{li:02d}_r{rk}.safetensors"
        st_save_file(raw_tensors, str(dst_st))
        meta = dict(entry["meta"])
        meta["tensor_sha256"] = tensor_sha256
        meta["safetensors_sha256"] = _sha256_file(dst_st)
        (out_bvt_dir / f"layer_{li:02d}_r{rk}.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        written += 1

    return {"out_bvt_dir": str(out_bvt_dir), "shards_written": written}


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack or unpack standalone Hugging Face BVT safetensors checkpoints")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Pack base HF checkpoint + BVT shards into a standalone HF checkpoint")
    p_pack.add_argument("--base-model-dir", type=Path, required=True)
    p_pack.add_argument("--bvt-shards-dir", type=Path, required=True)
    p_pack.add_argument("--out-dir", type=Path, required=True)
    p_pack.add_argument("--routed-expert-regex", default=DEFAULT_ROUTED_EXPERT_REGEX)
    p_pack.add_argument("--bvt-key-template", default=None)
    p_pack.add_argument("--max-shard-gb", type=float, default=4.5)
    p_pack.add_argument("--hardlink-pure-shards", action="store_true")
    p_pack.add_argument("--allocation-qc", type=Path, default=None)
    p_pack.add_argument("--no-sha256sums", action="store_true")
    p_pack.add_argument("--dry-run", action="store_true")

    p_unpack = sub.add_parser("unpack", help="Unpack `layer_XX_rY.{safetensors,json}` from a standalone HF BVT repo")
    p_unpack.add_argument("--hf-checkpoint-dir", type=Path, required=True)
    p_unpack.add_argument("--out-bvt-dir", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "pack":
        if args.dry_run:
            plan = plan_standalone_checkpoint(
                base_model_dir=args.base_model_dir,
                bvt_shards_dir=args.bvt_shards_dir,
                routed_expert_regex=args.routed_expert_regex,
                bvt_key_template=args.bvt_key_template,
            )
            plan.pop("first_shard_meta", None)
            print(json.dumps(plan, indent=2))
            return
        res = pack_standalone_checkpoint(
            base_model_dir=args.base_model_dir,
            bvt_shards_dir=args.bvt_shards_dir,
            out_dir=args.out_dir,
            routed_expert_regex=args.routed_expert_regex,
            bvt_key_template=args.bvt_key_template,
            max_shard_gb=args.max_shard_gb,
            hardlink_pure_shards=args.hardlink_pure_shards,
            allocation_qc_path=args.allocation_qc,
            write_sha256sums=not args.no_sha256sums,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "unpack":
        res = unpack_bvt_dir_from_hf(args.hf_checkpoint_dir, args.out_bvt_dir)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
