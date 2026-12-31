# SPDX-License-Identifier: Apache-2.0
"""QuantKit CLI (`quantkit quant | pack | doctor | protocols | adapters`)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from bvt_v41.turbo_codec import load_bvt_v4_luts
from quantkit import __version__
from quantkit.adapters.base import get_adapter, list_adapters
from quantkit.config import (
    DEFAULT_CALIB_DATASET,
    DEFAULT_MIX_RECIPE,
    build_job_config,
    parse_kv_options,
)
from quantkit.core.calib import CalibPacker
from quantkit.core.jit_cache import default_cache_dir, detect_cuda_arch
from quantkit.core.protocol import get_protocol, list_protocols
from quantkit.core.receipt import probe_hardware_telemetry
from quantkit.core.runner import QuantKitRunner
from trellis_residual._cuda_jit import find_cccl_includes, find_host_cxx, find_nvcc


def _cmd_protocols(args: argparse.Namespace) -> int:
    protos = list_protocols()
    if args.describe:
        p = get_protocol(args.describe)
        opts = p.parse_options({})
        info = {
            "name": p.name,
            "abi_version": p.abi_version,
            "abi_fingerprint": p.abi_fingerprint(opts),
            "default_options": opts,
            "rate_menu": [
                {"rate_id": r.rate_id, "label": r.label, "code_bpw": r.code_bpw, "n01_mse": r.n01_mse, "group": r.group}
                for r in p.rate_menu(opts)
            ],
            "transform_constraints": p.transform_constraints(opts).__dict__,
            "runtime_compatibility": p.runtime_compatibility(opts).__dict__,
            "lut_digests": p.lut_digests(opts),
        }
        print(json.dumps(info, indent=2))
        return 0

    rows = []
    for p in protos:
        opts = p.parse_options({})
        compat = p.runtime_compatibility(opts)
        rates = p.rate_menu(opts)
        rows.append(
            {
                "name": p.name,
                "abi_version": p.abi_version,
                "rates": [r.label for r in rates],
                "engines": list(compat.engines),
                "hf_quant_method": compat.hf_quant_method,
            }
        )
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        for r in rows:
            print(f"{r['name']:12s} abi={r['abi_version']:16s} engines={','.join(r['engines'])} rates={','.join(r['rates'])}")
    return 0


def _cmd_adapters(args: argparse.Namespace) -> int:
    if args.model:
        ad = get_adapter("auto", model_dir=Path(args.model))
        spec = ad.inspect_model(Path(args.model), tp_size=args.tp, trust_remote_code=args.trust_remote_code)
        payload = {"adapter": ad.name, "version": ad.version, "model_spec": spec.__dict__}
        print(json.dumps(payload, indent=2, default=str))
        return 0

    rows = [{"name": a.name, "version": a.version, "class": a.__class__.__name__} for a in list_adapters()]
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        for r in rows:
            print(f"{r['name']:12s} v{r['version']:6s} ({r['class']})")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    work_p = Path(args.work_dir)
    probe_dir = work_p if work_p.exists() else Path(".")
    disk = shutil.disk_usage(probe_dir)
    shm_free_gb: Optional[float] = None
    if Path("/dev/shm").is_dir():
        try:
            shm_free_gb = round(shutil.disk_usage("/dev/shm").free / float(1024 ** 3), 2)
        except OSError:
            shm_free_gb = None

    ram_gb: Optional[float] = None
    if hasattr(os, "sysconf"):
        try:
            ram_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / float(1024 ** 3), 2)
        except OSError:
            ram_gb = None

    luts_ok = False
    lut_shas: Dict[str, str] = {}
    lut_err: Optional[str] = None
    try:
        luts = load_bvt_v4_luts()
        luts_ok = True
        lut_shas = {k: str(v) for k, v in luts.items() if k.endswith("_sha256")}
    except Exception as exc:
        lut_err = str(exc)

    gpus = [int(g) for g in args.gpus.split(",") if g.strip()] if args.gpus else [0]
    hw = probe_hardware_telemetry(gpus)
    hf_token_present = bool(
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or Path("~/.cache/huggingface/token").expanduser().is_file()
    )

    model_check: Optional[Dict[str, Any]] = None
    if args.model:
        mp = Path(args.model)
        if mp.is_dir():
            ad = get_adapter("auto", model_dir=mp)
            spec = ad.inspect_model(mp, tp_size=args.tp, trust_remote_code=args.trust_remote_code)
            model_check = {
                "local": True,
                "adapter": ad.name,
                "num_layers": spec.num_layers,
                "quant_layers": len(spec.quant_layers),
                "h_dim": spec.h_dim,
                "i_local": spec.i_local,
                "swiglu_limit": spec.swiglu_limit,
            }
        else:
            model_check = {"local": False, "repo_id": args.model, "hf_token_present": hf_token_present}

    report = {
        "quantkit_version": __version__,
        "hardware": hw,
        "cuda_arch": os.environ.get("QUANTKIT_CUDA_ARCH") or detect_cuda_arch(),
        "nvcc": find_nvcc(),
        "host_cxx": find_host_cxx(),
        "cccl_includes": find_cccl_includes(),
        "jit_cache_dir": str(default_cache_dir()),
        "disk_free_gb": round(disk.free / float(1024 ** 3), 2),
        "ram_total_gb": ram_gb,
        "dev_shm_free_gb": shm_free_gb,
        "bundled_bvt_luts_ok": luts_ok,
        "bundled_bvt_lut_shas": lut_shas,
        "bundled_bvt_lut_error": lut_err,
        "hf_token_present": hf_token_present,
        "model_check": model_check,
    }
    print(json.dumps(report, indent=2))
    return 0 if luts_ok else 1


def _cmd_pack(args: argparse.Namespace) -> int:
    art = CalibPacker.pack_in_subprocess(
        model_dir=Path(args.model),
        pantry_dir=Path(args.calib),
        out_pt=Path(args.out),
        mix_arg=args.mix,
        sidecar_dir=Path(args.sidecar_dir) if args.sidecar_dir else None,
        effort_override=args.effort,
        seq_len=args.seq_len,
        target_seqs=args.target_seqs,
        seed=args.seed,
        chat_family=args.chat_family,
        trust_remote_code=args.trust_remote_code,
    )
    print(json.dumps(art.__dict__, indent=2, default=str))
    return 0


def _cmd_quant(args: argparse.Namespace) -> int:
    proto_opts = parse_kv_options(args.protocol_opt or [])
    overrides: Dict[str, Any] = {
        "model_id": args.model,
        "revision": args.revision,
        "trust_remote_code": args.trust_remote_code if args.trust_remote_code else None,
        "adapter": args.adapter,
        "protocol": args.protocol,
        "protocol_options": proto_opts if proto_opts else None,
        "target_bpw": args.target_bpw,
        "tp": args.tp,
        "gpus": [int(g) for g in args.gpus.split(",") if g.strip()] if args.gpus else None,
        "batch_seqs": args.batch_seqs,
        "strict_batch_parity": args.strict_batch_parity if args.strict_batch_parity else None,
        "low_ram": args.low_ram if args.low_ram else None,
        "calib.dataset": args.calib,
        "calib.mix": args.mix,
        "calib.sidecar_dir": args.sidecar_dir,
        "calib.effort": args.effort,
        "calib.seq_len": args.seq_len,
        "calib.target_seqs": args.target_seqs,
        "calib.seed": args.seed,
        "transforms.beta_act_dtype": args.beta_act_dtype,
        "allocator.depth_profile": args.depth_profile,
        "allocator.sensitivity_path": args.sensitivity,
        "work_dir": args.work_dir,
        "out_dir": args.out,
        "resume": args.resume if args.resume else None,
        "force_clean": args.force_clean if args.force_clean else None,
        "dry_run": args.dry_run if args.dry_run else None,
    }
    cfg = build_job_config(
        job_file=Path(args.config) if args.config else None,
        cli_overrides=overrides,
    )
    if not cfg.model_id:
        raise ValueError("Missing required --model (or model.id in --config)")
    runner = QuantKitRunner(cfg)
    result = runner.run()
    print(json.dumps(result, indent=2, default=str))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="quantkit", description="QuantKit universal quantization workbench")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # quantkit quant
    pq = sub.add_parser("quant", help="Run end-to-end quantization pipeline")
    pq.add_argument("--config", type=str, default=None, help="Declarative YAML/JSON job file")
    pq.add_argument("--protocol", type=str, default=None, help="Quantization protocol plugin (e.g. bvt)")
    pq.add_argument("--protocol-opt", action="append", default=[], help="Protocol option KEY=VAL (repeatable)")
    pq.add_argument("--model", type=str, default=None, help="Model directory or HF repo ID")
    pq.add_argument("--revision", type=str, default=None)
    pq.add_argument("--trust-remote-code", action="store_true")
    pq.add_argument("--adapter", type=str, default=None, help="ModelAdapter name or 'auto'")
    pq.add_argument("--target-bpw", type=float, default=None)
    pq.add_argument("--tp", type=int, default=None)
    pq.add_argument("--gpus", type=str, default=None, help="Comma-separated GPU IDs (e.g. 0,1,2,3)")
    pq.add_argument("--batch-seqs", type=int, default=None)
    pq.add_argument("--strict-batch-parity", action="store_true")
    pq.add_argument("--low-ram", action="store_true")
    pq.add_argument("--calib", type=str, default=None, help=f"Calibration pantry (default: {DEFAULT_CALIB_DATASET})")
    pq.add_argument("--mix", type=str, default=None, help=f"EidoCal recipe name or YAML path (default: {DEFAULT_MIX_RECIPE})")
    pq.add_argument("--sidecar-dir", type=str, default=None, help="Optional OPD sidecar directory")
    pq.add_argument("--effort", type=str, default=None)
    pq.add_argument("--seq-len", type=int, default=None)
    pq.add_argument("--target-seqs", type=int, default=None)
    pq.add_argument("--seed", type=int, default=None)
    pq.add_argument("--beta-act-dtype", type=str, default=None)
    pq.add_argument("--depth-profile", type=str, default=None)
    pq.add_argument("--sensitivity", type=str, default=None)
    pq.add_argument("--work-dir", type=str, default=None)
    pq.add_argument("--out", type=str, default=None)
    pq.add_argument("--resume", action="store_true")
    pq.add_argument("--force-clean", action="store_true")
    pq.add_argument("--dry-run", action="store_true")

    # quantkit pack
    pp = sub.add_parser("pack", help="Build BOS-clean, pad-masked calibration pack via eidocal_v12")
    pp.add_argument("--model", type=str, required=True)
    pp.add_argument("--calib", type=str, required=True)
    pp.add_argument("--mix", type=str, default=DEFAULT_MIX_RECIPE)
    pp.add_argument("--sidecar-dir", type=str, default=None)
    pp.add_argument("--effort", type=str, default=None)
    pp.add_argument("--seq-len", type=int, default=2048)
    pp.add_argument("--target-seqs", type=int, default=256)
    pp.add_argument("--seed", type=int, default=20261230)
    pp.add_argument("--chat-family", type=str, default="generic")
    pp.add_argument("--trust-remote-code", action="store_true")
    pp.add_argument("--out", type=str, required=True)

    # quantkit doctor
    pd = sub.add_parser("doctor", help="Preflight environment, CUDA/nvcc, LUT SHA, and disk/RAM check")
    pd.add_argument("--model", type=str, default=None)
    pd.add_argument("--tp", type=int, default=1)
    pd.add_argument("--gpus", type=str, default="0")
    pd.add_argument("--work-dir", type=str, default=".")
    pd.add_argument("--trust-remote-code", action="store_true")

    # quantkit protocols
    ppr = sub.add_parser("protocols", help="List or describe registered quantization protocols")
    ppr.add_argument("--describe", type=str, default=None)
    ppr.add_argument("--json", action="store_true")

    # quantkit adapters
    pa = sub.add_parser("adapters", help="List registered model adapters or inspect a model")
    pa.add_argument("--model", type=str, default=None)
    pa.add_argument("--tp", type=int, default=1)
    pa.add_argument("--trust-remote-code", action="store_true")
    pa.add_argument("--json", action="store_true")

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd == "protocols":
        return _cmd_protocols(args)
    if args.cmd == "adapters":
        return _cmd_adapters(args)
    if args.cmd == "doctor":
        return _cmd_doctor(args)
    if args.cmd == "pack":
        return _cmd_pack(args)
    if args.cmd == "quant":
        return _cmd_quant(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
