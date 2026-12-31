# SPDX-License-Identifier: Apache-2.0
"""Subprocess-Isolated Multi-GPU Execution Coordinator for QuantKit.

Strict architectural invariants (C3 + Reviewer Watchout #2):
  1. The coordinator parent process NEVER initializes CUDA (no `torch.cuda.*` context creation).
  2. Strict OS subprocess boundaries separate:
       Stage 1: CPU-only `CalibPacker` child process (`CUDA_VISIBLE_DEVICES=""`)
       Stage 2: Capture child process (`verify_batch_parity` + `capture_route_counts`)
       Stage 3: Rolling-wave Capture + `mp.spawn` Encode Worker Pool (1 process / GPU)
       Stage 4: CPU `exporter.py` + Gate 3 + `receipt.json` + `SHA256SUMS.txt`
  3. Capture + Encode overlap is ONLY permitted when Capture uses `<= 1` GPU (single-GPU streaming);
     when Capture requires multi-GPU TP (`TP_SHARDED_HOOKS`), Capture exits first so all GPUs & NCCL
     communicators release 100% of VRAM before Encode workers spawn!
  4. `/dev/shm` staging is ONLY used after explicitly verifying `shutil.disk_usage('/dev/shm').free`
     has sufficient headroom (>= 2x active bank size); otherwise falls back safely to `tmp_banks_dir`.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.multiprocessing as mp

from quantkit.adapters.base import ModelAdapter, get_adapter
from quantkit.config import (
    QuantJobConfig,
    RunFingerprint,
    WorkDirState,
    compute_model_digest,
    compute_tokenizer_and_template_digest,
)
from .allocator import resolve_depth_profile, solve_joint_kkt_allocation
from .calib import CalibPacker, resolve_mix_recipe
from .exporter import export_standalone_checkpoint
from .gates import verify_gate0_matrix, verify_gate1_swiglu_perm, verify_gate2_layer
from .jit_cache import default_cache_dir, detect_cuda_arch
from .protocol import QuantProtocol, get_protocol
from .receipt import build_receipt, write_receipt
from .transforms import HessianAndTransformEngine
from .types import (
    AllocationPlan,
    BatchParityReport,
    CaptureStrategy,
    LayerBank,
    ModelSpec,
    QuantizedLayerArtifact,
)


def shm_has_headroom(required_bytes: int, safety_mult: float = 2.0) -> bool:
    """Explicitly check `/dev/shm` free capacity before staging any rolling bank in shared memory."""
    shm = Path("/dev/shm")
    if not shm.is_dir():
        return False
    try:
        free = shutil.disk_usage(shm).free
        return free >= int(required_bytes * safety_mult)
    except OSError:
        return False


def can_overlap_capture_and_encode(strategy: CaptureStrategy, capture_gpu_count: int) -> bool:
    """Reviewer Watchout #2: overlap Capture + Encode ONLY when Capture uses `<= 1` GPU."""
    return strategy == CaptureStrategy.ROLLING_WAVE and int(capture_gpu_count) <= 1


def auto_tune_batch_sizes(device: torch.device, h_dim: int, i_local: int) -> Tuple[int, int]:
    """Select safe `(w13_batch_size, w2_batch_size)` based on actual GPU free VRAM."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return 2, 4
    free_b, _total_b = torch.cuda.mem_get_info(device)
    free_gb = free_b / float(1024 ** 3)
    if free_gb >= 64.0:
        w13_b = 8 if h_dim >= 5120 else 16
        w2_b = 32 if i_local <= 1024 else 16
    elif free_gb >= 32.0:
        w13_b = 4 if h_dim >= 5120 else 8
        w2_b = 16
    else:
        w13_b = 2
        w2_b = 8
    return w13_b, w2_b


def _encode_layer_worker(
    gpu_id: int,
    layer_idx: int,
    bank_paths: Tuple[str, ...],
    pass_splits: Optional[Tuple[int, ...]],
    job_dict: Dict[str, Any],
    model_dir_str: str,
    model_spec_dict: Dict[str, Any],
    layer_plan_dict: Dict[str, Any],
    shards_dir_str: str,
    encode_hash: str,
    result_q: Any,
) -> None:
    """Isolated spawned worker encoding one layer on `cuda:{gpu_id}` (or CPU in dry/unit runs)."""
    try:
        use_cuda = gpu_id >= 0 and torch.cuda.is_available()
        if use_cuda:
            torch.cuda.set_device(gpu_id)
            dev = torch.device(f"cuda:{gpu_id}")
        else:
            dev = torch.device("cpu")

        protocol = get_protocol(job_dict["protocol"])
        proto_opts = protocol.parse_options(job_dict["protocol_options"])
        adapter = get_adapter(job_dict["adapter_resolved"])
        model_spec = ModelSpec(**model_spec_dict)
        from .types import LayerPlan

        layer_plan = LayerPlan(
            layer_idx=int(layer_plan_dict["layer_idx"]),
            role_rates=layer_plan_dict["role_rates"],
            pass_reld_weights=tuple(layer_plan_dict["pass_reld_weights"])
            if layer_plan_dict.get("pass_reld_weights")
            else None,
        )

        # Load single or split (C0 + C1) bank into Host RAM without requiring a merged disk file!
        loaded = [torch.load(p, map_location="cpu", weights_only=True) for p in bank_paths]
        if len(loaded) == 1:
            b0 = loaded[0]
            bank = LayerBank(
                layer_idx=layer_idx,
                x_cpu=b0["X"],
                route_ids=b0.get("route_ids"),
                route_weights=b0.get("route_weights"),
                pass_token_splits=pass_splits,
                disk_paths=tuple(Path(p) for p in bank_paths),
            )
        else:
            xs = [b["X"] for b in loaded]
            rids = [b["route_ids"] for b in loaded if b.get("route_ids") is not None]
            rws = [b["route_weights"] for b in loaded if b.get("route_weights") is not None]
            splits = tuple(int(x.shape[0]) for x in xs)
            bank = LayerBank(
                layer_idx=layer_idx,
                x_cpu=torch.cat(xs, dim=0),
                route_ids=torch.cat(rids, dim=0) if len(rids) == len(loaded) else None,
                route_weights=torch.cat(rws, dim=0) if len(rws) == len(loaded) else None,
                pass_token_splits=splits,
                disk_paths=tuple(Path(p) for p in bank_paths),
            )

        ctx = protocol.create_context(dev, default_cache_dir(), proto_opts)
        layer_ctx = protocol.prepare_layer(layer_idx, layer_plan, proto_opts)
        block = adapter.load_layer_block(Path(model_dir_str), model_spec, layer_idx, dev)

        from quantkit.config import TransformConfig

        t_cfg = TransformConfig(**job_dict["transforms"])
        engine = HessianAndTransformEngine(
            protocol=protocol, protocol_options=proto_opts, transform_cfg=t_cfg
        )
        w13_b, w2_b = auto_tune_batch_sizes(dev, model_spec.h_dim, model_spec.i_local)

        t0 = time.time()
        res = engine.encode_swiglu_moe_block(
            ctx=ctx,
            block=block,
            bank=bank,
            layer_plan=layer_plan,
            layer_ctx=layer_ctx,
            model_spec=model_spec,
            device=dev,
            w13_batch_size=w13_b,
            w2_batch_size=w2_b,
            gate0_fn=verify_gate0_matrix,
            gate1_fn=verify_gate1_swiglu_perm,
        )
        res.metrics["elapsed_s"] = round(time.time() - t0, 2)

        # Gate 2 BEFORE writing/unlinking banks
        verify_gate2_layer(
            layer_idx=layer_idx,
            metrics=res.metrics,
            layer_plan=layer_plan,
            rate_menu=protocol.rate_menu(proto_opts),
            protocol=protocol,
            layer_ctx=layer_ctx,
            options=proto_opts,
        )

        art = protocol.export_layer(
            layer_idx=layer_idx,
            block=block,
            encoded_by_linear=res.encoded_by_linear,
            tp_size=model_spec.tp_size,
            out_dir=Path(shards_dir_str),
            layer_ctx=layer_ctx,
            model_spec=model_spec,
            encode_hash=encode_hash,
            options=proto_opts,
        )
        result_q.put(
            {
                "layer_idx": layer_idx,
                "tp_size": art.tp_size,
                "shard_paths": [str(p) for p in art.shard_paths],
                "meta_paths": [str(p) for p in art.meta_paths],
                "metrics": res.metrics,
                "encode_hash": encode_hash,
            }
        )
    except Exception as exc:
        import traceback

        result_q.put({"layer_idx": layer_idx, "error": f"{exc}\n{traceback.format_exc()}"})


@dataclass
class DryRunPlan:
    model_spec: ModelSpec
    protocol_name: str
    adapter_name: str
    capture_strategy: CaptureStrategy
    fingerprint: RunFingerprint
    allocation_plan: AllocationPlan
    estimated_nvme_gb: float


class QuantKitRunner:
    """Coordinator orchestrating all stages without ever initializing CUDA in the parent process."""

    def __init__(self, cfg: QuantJobConfig):
        self.cfg = cfg

    def _resolve_model_dir(self) -> Path:
        p = Path(self.cfg.model_id)
        if p.is_dir():
            return p
        raise FileNotFoundError(
            f"Local model directory {self.cfg.model_id!r} not found. "
            "Pre-download with `huggingface-cli download` or pass a local checkpoint path."
        )

    def build_plan_only(
        self,
        *,
        model_dir: Path,
        protocol: QuantProtocol,
        adapter: ModelAdapter,
        synthetic_route_counts: Optional[Mapping[int, Sequence[float]]] = None,
    ) -> DryRunPlan:
        """Compute full `ModelSpec`, `RunFingerprint`, and `AllocationPlan` with zero GPU usage."""
        proto_opts = protocol.parse_options(self.cfg.protocol_options)
        spec = adapter.inspect_model(model_dir, self.cfg.tp, trust_remote_code=self.cfg.trust_remote_code)
        mix_raw, _ = resolve_mix_recipe(self.cfg.calib.mix)

        model_digest = compute_model_digest(model_dir, self.cfg.revision)
        tok_d, tmpl_d = compute_tokenizer_and_template_digest(model_dir)
        sens_sha = None
        if self.cfg.allocator.sensitivity_path and Path(self.cfg.allocator.sensitivity_path).is_file():
            import hashlib

            sens_sha = hashlib.sha256(Path(self.cfg.allocator.sensitivity_path).read_bytes()).hexdigest()

        cuda_arch = os.environ.get("QUANTKIT_CUDA_ARCH", "host_auto")
        fp = RunFingerprint.compute(
            model_digest=model_digest,
            calib_dataset=self.cfg.calib.dataset,
            mix_canonical=mix_raw,
            sidecar_manifest_sha=None,
            tokenizer_digest=tok_d,
            chat_template_digest=tmpl_d,
            effort_map={"cli": self.cfg.calib.effort} if self.cfg.calib.effort else None,
            trust_remote_code=self.cfg.trust_remote_code,
            seq_len=self.cfg.calib.seq_len,
            target_seqs=self.cfg.calib.target_seqs,
            seed=self.cfg.calib.seed,
            adapter_name=adapter.name,
            adapter_version=adapter.version,
            protocol_name=protocol.name,
            protocol_abi_hash=protocol.abi_fingerprint(proto_opts),
            target_bpw=self.cfg.target_bpw,
            tp=self.cfg.tp,
            allocator_policy=self.cfg.to_dict()["allocator"],
            sensitivity_sha=sens_sha,
            transform_config=self.cfg.to_dict()["transforms"],
            protocol_options=proto_opts,
            lut_digests=protocol.lut_digests(proto_opts),
            kernel_source_sha=protocol.kernel_source_sha(proto_opts),
            cuda_arch=cuda_arch,
        )

        # Estimate NVMe & choose capture strategy
        work_p = Path(self.cfg.work_dir)
        probe_dir = work_p if work_p.exists() else work_p.parent
        avail_nvme_gb = shutil.disk_usage(probe_dir if probe_dir.exists() else Path(".")).free / float(1024 ** 3)
        avail_ram_gb = (
            os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / float(1024 ** 3)
            if hasattr(os, "sysconf")
            else 64.0
        )
        strategy = adapter.select_capture_strategy(spec, self.cfg.gpus, avail_nvme_gb, avail_ram_gb)

        # Route counts (synthetic uniform if dry-run before capture)
        if synthetic_route_counts is None:
            n_exp = max(spec.num_experts, 1)
            rc = {lay: [1000.0] * n_exp for lay in spec.quant_layers}
        else:
            rc = {int(k): list(v) for k, v in synthetic_route_counts.items()}

        alloc = solve_joint_kkt_allocation(
            protocol=protocol,
            model_spec=spec,
            route_counts=rc,
            target_bpw=self.cfg.target_bpw,
            policy=self.cfg.allocator,
            protocol_options=proto_opts,
        )
        n_active = self.cfg.calib.target_seqs * self.cfg.calib.seq_len
        one_bank_gb = (n_active * max(spec.h_dim, 1) * 2) / float(1024 ** 3)
        n_waves = max(len(spec.loop_layers), len(self.cfg.gpus))
        est_nvme = one_bank_gb * n_waves if strategy == CaptureStrategy.ROLLING_WAVE else 0.0

        return DryRunPlan(
            model_spec=spec,
            protocol_name=protocol.name,
            adapter_name=adapter.name,
            capture_strategy=strategy,
            fingerprint=fp,
            allocation_plan=alloc,
            estimated_nvme_gb=round(est_nvme, 2),
        )

    def run(self) -> Dict[str, Any]:
        """Run full QuantKit pipeline (or dry-run plan if `cfg.dry_run=True`)."""
        model_dir = self._resolve_model_dir()
        protocol = get_protocol(self.cfg.protocol)
        adapter = get_adapter(self.cfg.adapter, model_dir=model_dir)
        plan = self.build_plan_only(model_dir=model_dir, protocol=protocol, adapter=adapter)

        if self.cfg.dry_run:
            return {
                "dry_run": True,
                "protocol": plan.protocol_name,
                "adapter": plan.adapter_name,
                "capture_strategy": plan.capture_strategy.value,
                "fingerprint": plan.fingerprint.to_dict(),
                "allocation_summary": plan.allocation_plan.summary,
                "estimated_nvme_gb": plan.estimated_nvme_gb,
            }

        work_dir = Path(self.cfg.work_dir)
        state_mgr = WorkDirState(work_dir)
        state = state_mgr.validate_or_initialize(
            plan.fingerprint, resume=self.cfg.resume, force_clean=self.cfg.force_clean
        )

        # Stage 1: CPU-isolated calibration pack
        pack_pt = work_dir / "calib_pack.pt"
        if not pack_pt.is_file():
            pantry_dir = Path(self.cfg.calib.dataset)
            if not pantry_dir.is_dir():
                raise FileNotFoundError(
                    f"Calibration pantry {self.cfg.calib.dataset!r} is not a local directory. "
                    "Pass a local EidoCal-PTQ v1.2.1 snapshot path to --calib."
                )
            CalibPacker.pack_in_subprocess(
                model_dir=model_dir,
                pantry_dir=pantry_dir,
                out_pt=pack_pt,
                mix_arg=self.cfg.calib.mix,
                sidecar_dir=Path(self.cfg.calib.sidecar_dir) if self.cfg.calib.sidecar_dir else None,
                effort_override=self.cfg.calib.effort,
                seq_len=self.cfg.calib.seq_len,
                target_seqs=self.cfg.calib.target_seqs,
                seed=self.cfg.calib.seed,
                chat_family=plan.model_spec.chat_family,
                trust_remote_code=self.cfg.trust_remote_code,
            )

        tok_obj = torch.load(pack_pt, map_location="cpu", weights_only=True)
        input_ids = tok_obj["input_ids"].long()
        real_lens = tok_obj["real_token_lengths"].long()

        # Stage 2: Mandatory startup B>1 vs B=1 parity gate (in adapter capture process)
        n_probe = min(4, int(input_ids.shape[0]))
        T = int(input_ids.shape[1])
        # Build explicit variable-length padded probe to catch pad-bleed!
        var_lens = torch.tensor(
            [min(int(real_lens[i].item()), max(32, T // (1 << min(i, 2)))) for i in range(n_probe)],
            dtype=torch.int64,
        )
        parity: BatchParityReport = adapter.verify_batch_parity(
            model_dir=model_dir,
            spec=plan.model_spec,
            sample_input_ids=input_ids[:n_probe],
            sample_real_lens=var_lens,
            batch_seqs=self.cfg.batch_seqs,
            gpus=self.cfg.gpus,
            strict=self.cfg.strict_batch_parity,
        )
        state["telemetry"]["batch_parity"] = {
            "tested_batch_seqs": parity.tested_batch_seqs,
            "effective_batch_seqs": parity.effective_batch_seqs,
            "max_rel_l2": parity.max_rel_l2,
            "fell_back_to_b1": parity.fell_back_to_b1,
        }
        state_mgr.save(state)

        # Stage 2b: Route counts capture
        rc_path = work_dir / "route_counts.json"
        if rc_path.is_file():
            route_counts = {int(k): v for k, v in json.loads(rc_path.read_text(encoding="utf-8")).items()}
        else:
            route_counts = adapter.capture_route_counts(
                model_dir=model_dir,
                spec=plan.model_spec,
                input_ids=input_ids,
                real_lens=real_lens,
                effective_batch_seqs=parity.effective_batch_seqs,
                gpus=self.cfg.gpus,
            )
            rc_path.write_text(json.dumps({str(k): v for k, v in route_counts.items()}, indent=2) + "\n")

        # Stage 3a: Unified Joint Global KKT Allocation
        proto_opts = protocol.parse_options(self.cfg.protocol_options)
        alloc_plan = solve_joint_kkt_allocation(
            protocol=protocol,
            model_spec=plan.model_spec,
            route_counts=route_counts,
            target_bpw=self.cfg.target_bpw,
            policy=self.cfg.allocator,
            protocol_options=proto_opts,
        )
        (work_dir / "allocation_plan.json").write_text(
            json.dumps(alloc_plan.summary, indent=2) + "\n", encoding="utf-8"
        )

        # Stage 3b: Rolling-wave Capture + Spawned Encode Worker Pool
        shards_dir = work_dir / "shards"
        tmp_banks = work_dir / "rolling_banks"
        shards_dir.mkdir(parents=True, exist_ok=True)
        tmp_banks.mkdir(parents=True, exist_ok=True)

        completed_map: Dict[str, Any] = state.setdefault("completed_layers", {})
        layers_needed = {
            lay
            for lay in alloc_plan.layers
            if str(lay) not in completed_map
            or completed_map[str(lay)].get("encode_hash") != plan.fingerprint.encode_hash
        }

        all_artifacts: List[QuantizedLayerArtifact] = []
        for lay_s, info in completed_map.items():
            if int(lay_s) not in layers_needed:
                all_artifacts.append(
                    QuantizedLayerArtifact(
                        layer_idx=int(lay_s),
                        tp_size=int(info["tp_size"]),
                        shard_paths=[Path(p) for p in info["shard_paths"]],
                        meta_paths=[Path(p) for p in info["meta_paths"]],
                        metrics=dict(info["metrics"]),
                        encode_hash=str(info["encode_hash"]),
                    )
                )

        if layers_needed:
            job_payload = self.cfg.to_dict()
            job_payload["adapter_resolved"] = adapter.name
            spec_dict = {
                f: getattr(plan.model_spec, f)
                for f in ModelSpec.__dataclass_fields__
            }

            wave: List[LayerBank] = []
            gpus_use = list(self.cfg.gpus) if self.cfg.gpus else [-1]
            mp_ctx = mp.get_context("spawn")

            def _flush_wave() -> None:
                nonlocal wave
                if not wave:
                    return
                q = mp_ctx.Queue()
                procs = []
                for idx_w, bk in enumerate(wave):
                    lp = alloc_plan.layer_plan(bk.layer_idx)
                    lp_d = {
                        "layer_idx": lp.layer_idx,
                        "role_rates": lp.role_rates,
                        "pass_reld_weights": list(lp.pass_reld_weights) if lp.pass_reld_weights else None,
                    }
                    p = mp_ctx.Process(
                        target=_encode_layer_worker,
                        args=(
                            gpus_use[idx_w % len(gpus_use)],
                            bk.layer_idx,
                            tuple(str(p) for p in bk.disk_paths),
                            bk.pass_token_splits,
                            job_payload,
                            str(model_dir),
                            spec_dict,
                            lp_d,
                            str(shards_dir),
                            plan.fingerprint.encode_hash,
                            q,
                        ),
                    )
                    p.start()
                    procs.append(p)
                for _ in wave:
                    rec = q.get()
                    if "error" in rec:
                        for p in procs:
                            p.terminate()
                        raise RuntimeError(f"Layer encode failed on L{rec.get('layer_idx')}: {rec['error']}")
                    art = QuantizedLayerArtifact(
                        layer_idx=int(rec["layer_idx"]),
                        tp_size=int(rec["tp_size"]),
                        shard_paths=[Path(p) for p in rec["shard_paths"]],
                        meta_paths=[Path(p) for p in rec["meta_paths"]],
                        metrics=dict(rec["metrics"]),
                        encode_hash=str(rec["encode_hash"]),
                    )
                    all_artifacts.append(art)
                    completed_map[str(art.layer_idx)] = rec
                for p in procs:
                    p.join()
                state_mgr.save(state)
                # Delete temporary rolling banks ONLY after Gate 2 + atomic shard write succeeded!
                for bk in wave:
                    for dp in bk.disk_paths:
                        if dp.is_file():
                            dp.unlink()
                wave = []

            for bank in adapter.stream_layer_banks(
                model_dir=model_dir,
                spec=plan.model_spec,
                input_ids=input_ids,
                real_lens=real_lens,
                effective_batch_seqs=parity.effective_batch_seqs,
                layers_needed=layers_needed,
                tmp_banks_dir=tmp_banks,
                gpus=self.cfg.gpus,
            ):
                wave.append(bank)
                if len(wave) >= len(gpus_use):
                    _flush_wave()
            _flush_wave()

        # Stage 4: Export standalone HF checkpoint + Gate 3 + receipt.json
        out_dir = Path(self.cfg.out_dir)
        export_report = export_standalone_checkpoint(
            base_model_dir=model_dir,
            layer_artifacts=all_artifacts,
            out_dir=out_dir,
            model_spec=plan.model_spec,
            is_replaced_key_fn=adapter.is_replaced_weight_key,
            protocol=protocol,
            alloc_summary=alloc_plan.summary,
            options=proto_opts,
        )

        codec_block = protocol.quantization_config_dict(all_artifacts, alloc_plan.summary, plan.model_spec, proto_opts)
        receipt = build_receipt(
            model_spec=plan.model_spec,
            realized_bpw=alloc_plan.realized_eff_bpw,
            calib_dataset=self.cfg.calib.dataset,
            protocol_name=protocol.name,
            codec_block={
                "token": codec_block.get("codec", protocol.name.upper()),
                "tile_layout": codec_block.get("tile_layout", protocol.abi_version),
                "sign_xor_mode": codec_block.get("sign_xor_mode", "none"),
                "rate_ids": codec_block.get("rate_ids", []),
                "rate_s_bits": codec_block.get("rate_s_bits", []),
                "lut_plane1_sha256": codec_block.get("lut_plane1_sha256"),
                "lut_plane2_sha256": codec_block.get("lut_plane2_sha256"),
                "vernier_delta": codec_block.get("vernier_delta"),
            },
            fingerprint=plan.fingerprint,
            parity_report=parity,
            alloc_summary=alloc_plan.summary,
            export_report=export_report,
            layer_metrics=[{"layer": a.layer_idx, **a.metrics} for a in sorted(all_artifacts, key=lambda x: x.layer_idx)],
            gpus=self.cfg.gpus,
            artifacts=["model.safetensors.index.json", "config.json", "SHA256SUMS.txt"],
        )
        write_receipt(out_dir / "receipt.json", receipt)
        return {"export": export_report, "receipt": str(out_dir / "receipt.json")}
