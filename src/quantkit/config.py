# SPDX-License-Identifier: Apache-2.0
"""QuantKit declarative job config, CLI merge, and stage-scoped cryptographic RunFingerprint."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

JOB_SCHEMA_VERSION = "quantkit.job.v1"
STATE_SCHEMA_VERSION = "quantkit.state.v1"
DEFAULT_CALIB_DATASET = "local-inference-lab/eidocal-ptq@v1.2.2"
DEFAULT_MIX_RECIPE = "ptq_default_en80_multi20.yaml"


def _canonical_sha256(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


@dataclass
class TransformConfig:
    free_swiglu_perm: bool = True
    free_swiglu_snake: bool = True
    free_swiglu_sub_block_size: Optional[int] = None  # e.g. 256 for universal tp_degree=1 -> TP=2/4/8 commutation
    free_swiglu_tp_perm_divisor: Optional[int] = None  # alternative divisor of I_local (e.g. 8 on I=2048 -> 256)
    output_fisher: bool = True
    fisher_power: float = 0.5
    fisher_min_weight: float = 0.30
    fisher_max_weight: float = 3.50
    eb_n0_w1: float = 512.0
    eb_n0_w2: float = 256.0
    ledoit_wolf_eta: float = 0.0
    ledoit_wolf_eta_w2: float = 0.0  # optional W2-only LW shrinkage (recommended 0.28 for MoE W2)
    damp_w1: float = 0.05
    damp_w2: float = 0.08
    max_damp: float = 0.50
    beta_fold: bool = True
    beta_act_dtype: str = "auto"  # auto | mxfp8_bs32 | fp8 | bf16
    beta_clip: Tuple[float, float] = (0.95, 1.05)
    beta_min_tokens: int = 64
    bilinear_d_plus: bool = False  # opt-in only; fail-closed under swiglu_limit or non-swiglu

    def effective_lw_eta_w2(self) -> float:
        """Return effective Ledoit-Wolf shrinkage for MoE W2 (falls back to `ledoit_wolf_eta`)."""
        return float(self.ledoit_wolf_eta_w2) if self.ledoit_wolf_eta_w2 > 0.0 else float(self.ledoit_wolf_eta)


@dataclass
class AllocatorPolicy:
    depth_profile: str = "auto"  # auto -> uniform (1-rate) | loaded_json (if sensitivity) | warped_hann; also backward_fisher
    sensitivity_path: Optional[str] = None
    route_exp: float = 0.50  # sqrt(rc)
    c_min: float = 0.0  # strictly zero artificial bitrate floor
    min_rate_bpw: float = 2.0  # 0% R150 floor by default
    min_rate_loop_bpw: Optional[float] = None
    loop_pole_layers: Tuple[int, ...] = ()
    w2_mult: float = 0.80
    layer_sens_power: Optional[float] = None  # None -> 1.0 for backward_fisher, 0.50 for legacy loaded_json
    max_vernier_frac: float = 0.0
    max_dual_plane_param_frac: Optional[float] = None  # parameter-weighted cap across w13+w2 when set
    allow_w1_vernier_layers: Tuple[int, ...] = ()
    mtp_policy: str = "pin_r250"  # pin_r250 | match_mean | exclude_quant
    warped_hann_gamma: float = 1.0
    warped_hann_early_amp: float = 0.65
    warped_hann_late_amp: float = 0.55
    warped_hann_early_u0: float = 0.22
    warped_hann_late_u1: float = 0.18
    warped_hann_loop_boost: float = 1.25
    cascade_amp: float = 0.0  # optional additive early-layer cascade weight (recommended 1.60 on MoE+DSA)
    cascade_cutoff: int = 20
    cascade_power: float = 1.2


@dataclass
class CalibConfig:
    dataset: str = DEFAULT_CALIB_DATASET
    mix: str = DEFAULT_MIX_RECIPE
    sidecar_dir: Optional[str] = None
    effort: Optional[str] = None
    seq_len: int = 2048
    target_seqs: int = 256
    seed: int = 20261230


@dataclass
class QuantJobConfig:
    schema: str = JOB_SCHEMA_VERSION
    model_id: str = ""
    revision: str = "main"
    trust_remote_code: bool = False
    adapter: str = "auto"
    protocol: str = "bvt"
    protocol_options: Dict[str, Any] = field(default_factory=dict)
    target_bpw: float = 3.30
    tp: int = 1
    gpus: List[int] = field(default_factory=lambda: [0])
    batch_seqs: int = 8
    strict_batch_parity: bool = False
    low_ram: bool = False
    calib: CalibConfig = field(default_factory=CalibConfig)
    transforms: TransformConfig = field(default_factory=TransformConfig)
    allocator: AllocatorPolicy = field(default_factory=AllocatorPolicy)
    work_dir: str = "./quantkit_work"
    out_dir: str = "./quantkit_out"
    resume: bool = False
    force_clean: bool = False
    dry_run: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_kv_options(pairs: Sequence[str]) -> Dict[str, Any]:
    """Parse repeatable `--protocol-opt KEY=VAL` tokens with safe scalar/list coercion."""
    out: Dict[str, Any] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"Invalid --protocol-opt {item!r}: expected KEY=VAL")
        k, raw_v = item.split("=", 1)
        k = k.strip()
        v_s = raw_v.strip()
        if not k:
            raise ValueError(f"Empty key in --protocol-opt {item!r}")
        if v_s.lower() in ("true", "false"):
            val: Any = v_s.lower() == "true"
        elif v_s.lower() == "none" or v_s.lower() == "null":
            val = None
        elif "," in v_s:
            parts = [p.strip() for p in v_s.split(",") if p.strip()]
            try:
                val = [int(p) for p in parts]
            except ValueError:
                val = parts
        else:
            try:
                val = int(v_s)
            except ValueError:
                try:
                    val = float(v_s)
                except ValueError:
                    val = v_s
        out[k] = val
    return out


def load_job_file(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"Job config {path} must deserialize to a mapping")
    schema = data.get("schema", JOB_SCHEMA_VERSION)
    if schema != JOB_SCHEMA_VERSION:
        raise ValueError(f"Unsupported job schema {schema!r}; expected {JOB_SCHEMA_VERSION!r}")
    return data


def build_job_config(
    *,
    job_file: Optional[Path] = None,
    cli_overrides: Optional[Mapping[str, Any]] = None,
) -> QuantJobConfig:
    """Merge declarative YAML/JSON job file with explicit CLI overrides (`CLI > file > defaults`)."""
    cfg = QuantJobConfig()
    if job_file is not None:
        raw = load_job_file(job_file)
        m = raw.get("model") or {}
        if "id" in m:
            cfg.model_id = str(m["id"])
        if "revision" in m:
            cfg.revision = str(m["revision"])
        if "trust_remote_code" in m:
            cfg.trust_remote_code = bool(m["trust_remote_code"])
        if "adapter" in m:
            cfg.adapter = str(m["adapter"])

        p = raw.get("protocol") or {}
        if "name" in p:
            cfg.protocol = str(p["name"])
        if isinstance(p.get("options"), dict):
            cfg.protocol_options.update(p["options"])

        q = raw.get("quant") or {}
        if "target_bpw" in q:
            cfg.target_bpw = float(q["target_bpw"])
        if "tp" in q:
            cfg.tp = int(q["tp"])
        if "gpus" in q:
            cfg.gpus = [int(g) for g in q["gpus"]]
        if "batch_seqs" in q:
            cfg.batch_seqs = int(q["batch_seqs"])
        if "strict_batch_parity" in q:
            cfg.strict_batch_parity = bool(q["strict_batch_parity"])
        if "low_ram" in q:
            cfg.low_ram = bool(q["low_ram"])

        c = raw.get("calib") or {}
        for fld in ("dataset", "mix", "sidecar_dir", "effort"):
            if fld in c:
                setattr(cfg.calib, fld, c[fld])
        for fld in ("seq_len", "target_seqs", "seed"):
            if fld in c:
                setattr(cfg.calib, fld, int(c[fld]))

        t = raw.get("transforms") or {}
        for k, v in t.items():
            if not hasattr(cfg.transforms, k):
                raise ValueError(f"Unknown transforms key in {job_file}: {k!r}")
            if k == "beta_clip":
                setattr(cfg.transforms, k, (float(v[0]), float(v[1])))
            else:
                setattr(cfg.transforms, k, v)

        a = raw.get("allocator") or {}
        pol = a.get("policy") or {}
        merged_a = {**{k: v for k, v in a.items() if k != "policy"}, **pol}
        for k, v in merged_a.items():
            if not hasattr(cfg.allocator, k):
                raise ValueError(f"Unknown allocator key in {job_file}: {k!r}")
            if k in ("loop_pole_layers", "allow_w1_vernier_layers"):
                setattr(cfg.allocator, k, tuple(int(x) for x in v))
            else:
                setattr(cfg.allocator, k, v)

        o = raw.get("output") or {}
        if "work_dir" in o:
            cfg.work_dir = str(o["work_dir"])
        if "out_dir" in o:
            cfg.out_dir = str(o["out_dir"])
        if "resume" in o:
            cfg.resume = bool(o["resume"])
        if "force_clean" in o:
            cfg.force_clean = bool(o["force_clean"])

    if cli_overrides:
        for k, v in cli_overrides.items():
            if v is None:
                continue
            if k == "protocol_options":
                cfg.protocol_options.update(dict(v))
            elif k == "gpus":
                cfg.gpus = [int(g) for g in v]
            elif k.startswith("calib."):
                setattr(cfg.calib, k.split(".", 1)[1], v)
            elif k.startswith("transforms."):
                setattr(cfg.transforms, k.split(".", 1)[1], v)
            elif k.startswith("allocator."):
                setattr(cfg.allocator, k.split(".", 1)[1], v)
            elif hasattr(cfg, k):
                setattr(cfg, k, v)
            else:
                raise ValueError(f"Unknown CLI override key: {k!r}")

    return cfg


def compute_model_digest(model_dir: Path, revision: str = "main") -> str:
    """Deterministic SHA-256 over immutable revision + `config.json` + safetensors index bytes."""
    h = hashlib.sha256()
    h.update(f"rev:{revision}\n".encode("utf-8"))
    for fname in (
        "config.json",
        "model.safetensors.index.json",
        "consolidated.safetensors.index.json",
    ):
        p = model_dir / fname
        if p.is_file():
            h.update(fname.encode("utf-8") + b"\0")
            h.update(p.read_bytes())
    single = model_dir / "model.safetensors"
    if single.is_file() and not (model_dir / "model.safetensors.index.json").is_file():
        with single.open("rb") as f:
            hdr_len = int.from_bytes(f.read(8), "little")
            hdr_bytes = f.read(min(hdr_len, 16 * 1024 * 1024))
        h.update(b"model.safetensors.hdr\0" + hdr_bytes)
    return h.hexdigest()


def compute_tokenizer_and_template_digest(model_dir: Path) -> Tuple[str, str]:
    """Return `(tokenizer_digest, chat_template_digest)` from model directory files."""
    tok_h = hashlib.sha256()
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "tekken.json"):
        p = model_dir / fname
        if p.is_file():
            tok_h.update(fname.encode("utf-8") + b"\0" + p.read_bytes())
    tmpl_h = hashlib.sha256()
    for p in sorted(model_dir.glob("chat_template*")):
        if p.is_file():
            tmpl_h.update(p.name.encode("utf-8") + b"\0" + p.read_bytes())
    tc = model_dir / "tokenizer_config.json"
    if tc.is_file():
        try:
            tc_d = json.loads(tc.read_text(encoding="utf-8"))
            if "chat_template" in tc_d:
                tmpl_h.update(str(tc_d["chat_template"]).encode("utf-8"))
        except Exception:
            pass
    return tok_h.hexdigest(), tmpl_h.hexdigest()


@dataclass(frozen=True)
class RunFingerprint:
    """Stage-scoped SHA-256 DAG for fail-closed `--resume` validation.

    NOTE: `effective_batch_seqs` and `parity_mode` are intentionally excluded from `capture_hash`
    (logged as telemetry only) so automatic `B=1` parity fallback never spuriously busts caches.
    """

    quantkit_schema: str
    model_digest: str
    pack_hash: str
    capture_hash: str
    alloc_hash: str
    encode_hash: str
    export_hash: str

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)

    @classmethod
    def compute(
        cls,
        *,
        model_digest: str,
        calib_dataset: str,
        mix_canonical: Mapping[str, Any],
        sidecar_manifest_sha: Optional[str],
        tokenizer_digest: str,
        chat_template_digest: str,
        effort_map: Optional[Mapping[str, str]],
        trust_remote_code: bool,
        seq_len: int,
        target_seqs: int,
        seed: int,
        adapter_name: str,
        adapter_version: str,
        protocol_name: str,
        protocol_abi_hash: str,
        target_bpw: float,
        tp: int,
        allocator_policy: Mapping[str, Any],
        sensitivity_sha: Optional[str],
        transform_config: Mapping[str, Any],
        protocol_options: Mapping[str, Any],
        lut_digests: Mapping[str, str],
        kernel_source_sha: str,
        cuda_arch: str,
        exporter_version: str = "quantkit.exporter.v1",
    ) -> "RunFingerprint":
        pack_hash = _canonical_sha256(
            {
                "schema": STATE_SCHEMA_VERSION,
                "calib_dataset": calib_dataset,
                "mix": mix_canonical,
                "sidecar_manifest_sha": sidecar_manifest_sha,
                "tokenizer_digest": tokenizer_digest,
                "chat_template_digest": chat_template_digest,
                "effort_map": dict(sorted((effort_map or {}).items())),
                "trust_remote_code": bool(trust_remote_code),
                "seq_len": int(seq_len),
                "target_seqs": int(target_seqs),
                "seed": int(seed),
            }
        )
        capture_hash = _canonical_sha256(
            {
                "model_digest": model_digest,
                "pack_hash": pack_hash,
                "adapter_name": adapter_name,
                "adapter_version": adapter_version,
            }
        )
        alloc_hash = _canonical_sha256(
            {
                "capture_hash": capture_hash,
                "protocol_name": protocol_name,
                "protocol_abi_hash": protocol_abi_hash,
                "target_bpw": round(float(target_bpw), 8),
                "tp": int(tp),
                "allocator_policy": allocator_policy,
                "sensitivity_sha": sensitivity_sha,
            }
        )
        encode_hash = _canonical_sha256(
            {
                "alloc_hash": alloc_hash,
                "transform_config": transform_config,
                "protocol_options": protocol_options,
                "lut_digests": dict(sorted(lut_digests.items())),
                "kernel_source_sha": kernel_source_sha,
                "cuda_arch": cuda_arch,
            }
        )
        export_hash = _canonical_sha256(
            {
                "encode_hash": encode_hash,
                "model_digest": model_digest,
                "exporter_version": exporter_version,
            }
        )
        return cls(
            quantkit_schema=STATE_SCHEMA_VERSION,
            model_digest=model_digest,
            pack_hash=pack_hash,
            capture_hash=capture_hash,
            alloc_hash=alloc_hash,
            encode_hash=encode_hash,
            export_hash=export_hash,
        )

    def diff_against(self, other: "RunFingerprint") -> Dict[str, Tuple[str, str]]:
        diffs: Dict[str, Tuple[str, str]] = {}
        for k in ("model_digest", "pack_hash", "capture_hash", "alloc_hash", "encode_hash", "export_hash"):
            v0 = getattr(self, k)
            v1 = getattr(other, k)
            if v0 != v1:
                diffs[k] = (v0, v1)
        return diffs


class ResumeConflictError(RuntimeError):
    """Raised fail-closed when `--work-dir` is dirty or stage hashes mismatch on `--resume`."""


class WorkDirState:
    """Manages atomic `.quantkit_state.json` and fail-closed resume/clean invariants."""

    STATE_FILE = ".quantkit_state.json"

    def __init__(self, work_dir: Path):
        self.work_dir = Path(work_dir)
        self.state_path = self.work_dir / self.STATE_FILE

    def validate_or_initialize(
        self,
        fingerprint: RunFingerprint,
        *,
        resume: bool,
        force_clean: bool,
    ) -> Dict[str, Any]:
        """Validate `--work-dir` cleanliness / stage hashes fail-closed.

        Rules:
          - Dirty non-empty `--work-dir` with neither `resume=True` nor `force_clean=True` -> fail closed.
          - `resume=True` with any hash mismatch and `force_clean=False` -> fail closed with stage diff.
          - `force_clean=True` purges only invalidated downstream stages while preserving valid upstream ones.
        """
        existing_entries = [p for p in self.work_dir.iterdir()] if self.work_dir.exists() else []
        if existing_entries and not resume and not force_clean:
            raise ResumeConflictError(
                f"Work directory {self.work_dir} is non-empty ({len(existing_entries)} entries). "
                "Pass --resume to continue a matching run or --force-clean to purge stale stages."
            )

        self.work_dir.mkdir(parents=True, exist_ok=True)
        prev: Optional[Dict[str, Any]] = None
        if self.state_path.is_file():
            prev = json.loads(self.state_path.read_text(encoding="utf-8"))

        if prev is None:
            if existing_entries and resume and not force_clean:
                raise ResumeConflictError(
                    f"Work directory {self.work_dir} is dirty without {self.STATE_FILE}; "
                    "refusing --resume (pass --force-clean to reset)."
                )
            state: Dict[str, Any] = {
                "schema": STATE_SCHEMA_VERSION,
                "fingerprint": fingerprint.to_dict(),
                "completed_layers": {},
                "telemetry": {},
            }
            self.save(state)
            return state

        prev_fp_d = prev.get("fingerprint") or {}
        prev_fp = RunFingerprint(
            quantkit_schema=str(prev_fp_d.get("quantkit_schema", "")),
            model_digest=str(prev_fp_d.get("model_digest", "")),
            pack_hash=str(prev_fp_d.get("pack_hash", "")),
            capture_hash=str(prev_fp_d.get("capture_hash", "")),
            alloc_hash=str(prev_fp_d.get("alloc_hash", "")),
            encode_hash=str(prev_fp_d.get("encode_hash", "")),
            export_hash=str(prev_fp_d.get("export_hash", "")),
        )
        diffs = prev_fp.diff_against(fingerprint)
        if diffs and not force_clean:
            lines = [f"  - {k}: saved={a[:12]}.. != current={b[:12]}.." for k, (a, b) in diffs.items()]
            raise ResumeConflictError(
                "Refusing --resume: cryptographic RunFingerprint mismatch in "
                f"{self.state_path}:\n" + "\n".join(lines) + "\nPass --force-clean or use a new --work-dir."
            )

        if diffs and force_clean:
            self._purge_invalidated(diffs, prev)
            prev["fingerprint"] = fingerprint.to_dict()
            self.save(prev)
        return prev

    def _purge_invalidated(self, diffs: Mapping[str, Tuple[str, str]], state: Dict[str, Any]) -> None:
        import shutil

        if "pack_hash" in diffs:
            for name in ("calib_pack.pt", "calib_pack.receipt.json"):
                p = self.work_dir / name
                if p.is_file():
                    p.unlink()
        if "capture_hash" in diffs or "model_digest" in diffs:
            for name in ("route_counts.json",):
                p = self.work_dir / name
                if p.is_file():
                    p.unlink()
            tb = self.work_dir / "rolling_banks"
            if tb.is_dir():
                shutil.rmtree(tb)
        if "alloc_hash" in diffs:
            p = self.work_dir / "allocation_plan.json"
            if p.is_file():
                p.unlink()
        if "encode_hash" in diffs:
            sd = self.work_dir / "shards"
            if sd.is_dir():
                shutil.rmtree(sd)
            state["completed_layers"] = {}

    def save(self, state: Mapping[str, Any]) -> None:
        tmp = self.work_dir / f".tmp_{self.STATE_FILE}.{os.getpid()}"
        payload = json.dumps(state, indent=2, sort_keys=True) + "\n"
        with tmp.open("w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.state_path)
