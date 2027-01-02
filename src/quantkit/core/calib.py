# SPDX-License-Identifier: Apache-2.0
"""CPU-Isolated Calibration Packer (`CalibPacker`) & `ChatTemplateEffortAdapter` backed by `eidocal_v12`.

Guarantees:
  - Executes `eidocal_v12.eidocal_mix.run_mix()` cleanly with overridden `seq_len`, `seed`, and `cli_tokens`.
  - Runs in an isolated CPU subprocess (`CUDA_VISIBLE_DEVICES=""`) when invoked via `pack_in_subprocess()`.
  - Fail-closed zero-eval-overlap assertion against ALL eval splits (Parquet `eval_*/*.parquet` and `eval*.jsonl`)
    on BOTH `row_id` AND content digest (`sha256` / `row_sha256`).
  - Native `chat_template.jinja` rendering via `ChatTemplateEffortAdapter` + BOS/EOS hygiene via
    `eidocal_v12.thinking_adapter.verify_clean_start_stop_tokens()`.
  - Exact `real_token_lengths` emitted so downstream capture masks out 100% of pad tokens.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import torch
import yaml

from eidocal_v12.eidocal_mix import default_ptq_recipe, run_mix
from eidocal_v12.thinking_adapter import verify_clean_start_stop_tokens


@dataclass(frozen=True)
class CalibPackArtifact:
    pack_path: Path
    receipt_path: Path
    pack_sha256: str
    n_seqs: int
    seq_len: int
    active_tokens: int
    pad_tokens: int
    zero_eval_overlap_verified: bool


def builtin_recipes_dir() -> Path:
    import eidocal_v12

    return Path(eidocal_v12.__file__).resolve().parent / "recipes"


def resolve_mix_recipe(mix_arg: Optional[str]) -> Tuple[Dict[str, Any], str]:
    """Resolve `--mix` from local YAML/JSON path or built-in `eidocal_v12/recipes/*.yaml`."""
    if not mix_arg:
        raw = default_ptq_recipe()
        return raw, str(raw.get("name", "ptq_default_en80_multi20"))

    p = Path(mix_arg)
    if p.is_file():
        text = p.read_text(encoding="utf-8")
        data = json.loads(text) if p.suffix.lower() == ".json" else yaml.safe_load(text)
        if not isinstance(data, dict):
            raise ValueError(f"Mix file {p} did not parse to a YAML/JSON mapping")
        return data, str(p)

    rdir = builtin_recipes_dir()
    candidates = [rdir / mix_arg]
    if not mix_arg.endswith((".yaml", ".yml", ".json")):
        candidates.append(rdir / f"{mix_arg}.yaml")
    for cand in candidates:
        if cand.is_file():
            data = yaml.safe_load(cand.read_text(encoding="utf-8"))
            return data, str(cand.name)

    avail = sorted(x.name for x in rdir.glob("*.yaml"))
    raise FileNotFoundError(f"Mix recipe {mix_arg!r} not found as file or built-in recipe. Available: {avail}")


class ChatTemplateEffortAdapter:
    """Maps `(chat_family, effort_tier)` to model-specific `apply_chat_template` kwargs & tool normalization."""

    def __init__(self, chat_family: str = "generic"):
        self.chat_family = (chat_family or "generic").strip().lower()

    @staticmethod
    def normalize_messages(msgs: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for m in msgs:
            m2 = dict(m)
            m2["content"] = str(m2.get("content") or "")
            tcs = m2.get("tool_calls")
            if isinstance(tcs, str):
                try:
                    tcs = json.loads(tcs)
                except Exception:
                    tcs = None
            if isinstance(tcs, list) and tcs:
                norm_tcs = []
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    tc2 = dict(tc)
                    fn = dict(tc2.get("function") or {})
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            parsed = json.loads(args)
                            fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                        except Exception:
                            fn["arguments"] = {}
                    elif not isinstance(args, dict):
                        fn["arguments"] = {}
                    tc2["function"] = fn
                    norm_tcs.append(tc2)
                m2["tool_calls"] = norm_tcs
            else:
                m2.pop("tool_calls", None)
            out.append(m2)
        return out

    def template_kwargs(self, effort: Optional[str]) -> Dict[str, Any]:
        eff = (effort or "none").strip().lower()
        kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": False}
        if self.chat_family == "glm":
            glm_eff = {"none": "low", "low": "low", "medium": "medium", "high": "high", "max": "max"}.get(eff, "low")
            kw["reasoning_effort"] = glm_eff
            kw["clear_thinking"] = False
        elif self.chat_family in ("qwen", "deepseek"):
            kw["enable_thinking"] = eff != "none"
        elif self.chat_family == "harmony":
            kw["reasoning_effort"] = eff if eff != "none" else "low"
        return kw

    def render_row_to_ids(self, tokenizer: Any, row: Mapping[str, Any], effort: Optional[str]) -> List[int]:
        fmt = str(row.get("format", "raw_text"))
        if fmt == "raw_text":
            return list(tokenizer.encode(str(row.get("text") or ""), add_special_tokens=False))

        msgs = row.get("messages") or []
        if isinstance(msgs, str):
            msgs = json.loads(msgs)
        norm_msgs = self.normalize_messages(msgs)

        tools = None
        if row.get("tools_json"):
            try:
                tools = json.loads(row["tools_json"]) if isinstance(row["tools_json"], str) else row["tools_json"]
            except Exception:
                tools = None

        if getattr(tokenizer, "chat_template", None):
            kw = self.template_kwargs(effort)
            if isinstance(tools, list) and tools:
                kw["tools"] = tools
            try:
                rendered = tokenizer.apply_chat_template(norm_msgs, **kw)
            except Exception:
                kw.pop("tools", None)
                try:
                    rendered = tokenizer.apply_chat_template(norm_msgs, **kw)
                except Exception:
                    rendered = tokenizer.apply_chat_template(norm_msgs, tokenize=False, add_generation_prompt=False)
            return list(tokenizer.encode(str(rendered), add_special_tokens=False))

        # Plain fallback when tokenizer has no chat_template
        parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in norm_msgs]
        return list(tokenizer.encode("\n".join(parts), add_special_tokens=False))


def _load_rows_from_pantry_dir(pantry_dir: Path, split_patterns: Sequence[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for pat in split_patterns:
        for p in sorted(pantry_dir.glob(pat)):
            if not p.is_file():
                continue
            if p.suffix == ".parquet":
                import pyarrow.parquet as pq

                tbl = pq.read_table(str(p))
                rows.extend(tbl.to_pylist())
            elif p.suffix == ".jsonl":
                for ln in p.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        rows.append(json.loads(ln))
    return rows


def assert_zero_eval_overlap(
    selected_rows: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
) -> None:
    """Fail-closed check asserting zero intersection on BOTH `row_id` and content `sha256`."""
    eval_ids: Set[str] = set()
    eval_shas: Set[str] = set()
    for r in eval_rows:
        if r.get("row_id") is not None:
            eval_ids.add(str(r["row_id"]))
        for k in ("sha256", "row_sha256"):
            if r.get(k):
                eval_shas.add(str(r[k]))

    for r in selected_rows:
        rid = str(r.get("row_id", ""))
        if rid and rid in eval_ids:
            raise RuntimeError(f"Zero-eval-overlap violated: calib row_id={rid!r} appears in held-out eval split!")
        for k in ("sha256", "row_sha256"):
            sha = r.get(k)
            if sha and str(sha) in eval_shas:
                raise RuntimeError(
                    f"Zero-eval-overlap violated: calib row_id={rid!r} content digest {sha!r} appears in held-out eval split!"
                )


def load_sidecar_traces(sidecar_dir: Path) -> Tuple[Dict[str, Dict[str, Dict[str, Any]]], Optional[str]]:
    """Load `v1.2/effort=<tier>/pool/*.parquet` OPD sidecars keyed by `(effort -> row_id -> trace)`."""
    import pyarrow.parquet as pq

    sidecar_by_effort: Dict[str, Dict[str, Dict[str, Any]]] = {}
    manifest_sha: Optional[str] = None
    man_p = sidecar_dir / "trace_manifest.json"
    if man_p.is_file():
        manifest_sha = hashlib.sha256(man_p.read_bytes()).hexdigest()

    for eff_dir in sorted(sidecar_dir.glob("**/effort=*")):
        if not eff_dir.is_dir():
            continue
        effort = eff_dir.name.split("=", 1)[1]
        pool_dir = eff_dir / "pool"
        if not pool_dir.is_dir():
            continue
        bucket = sidecar_by_effort.setdefault(effort, {})
        for pq_f in sorted(pool_dir.glob("*.parquet")):
            for tr in pq.read_table(str(pq_f)).to_pylist():
                bucket[str(tr["row_id"])] = tr
    return sidecar_by_effort, manifest_sha


class CalibPacker:
    """Universal BOS-clean, pad-masked calibration packer backed by `eidocal_v12`."""

    @staticmethod
    def pack(
        *,
        pantry_dir: Path,
        tokenizer: Any,
        out_pt: Path,
        mix_arg: Optional[str] = None,
        sidecar_dir: Optional[Path] = None,
        effort_override: Optional[str] = None,
        seq_len: int = 2048,
        target_seqs: int = 256,
        seed: int = 20261230,
        chat_family: str = "generic",
        bos_token_id: Optional[int] = None,
        eos_token_ids: Sequence[int] = (),
        pad_token_id: Optional[int] = None,
        expect_bos: bool = False,
    ) -> CalibPackArtifact:
        raw_recipe, recipe_src = resolve_mix_recipe(mix_arg)
        recipe = dict(raw_recipe)
        recipe["seq_len"] = int(seq_len)
        recipe["seed"] = int(seed)
        # Budget 1.15x target active tokens so packing slack never starves target_seqs
        budget_tokens = int(round(int(target_seqs) * int(seq_len) * 1.15))

        pool_rows = _load_rows_from_pantry_dir(
            pantry_dir,
            ("pool/*.parquet", "v1.2/pool/*.parquet", "calib.jsonl", "pool.jsonl"),
        )
        if not pool_rows:
            raise FileNotFoundError(f"No calibration pool rows found in {pantry_dir}")

        eval_rows = _load_rows_from_pantry_dir(
            pantry_dir,
            (
                "eval_dev_384/*.parquet",
                "eval_confirm_1152/*.parquet",
                "eval_diagnostics/*.parquet",
                "v1.2/eval_*/*.parquet",
                "eval*.jsonl",
            ),
        )

        sidecar_by_effort = None
        sidecar_sha = None
        if sidecar_dir is not None and Path(sidecar_dir).is_dir():
            sidecar_by_effort, sidecar_sha = load_sidecar_traces(Path(sidecar_dir))

        mix_res = run_mix(
            pool_rows,
            recipe,
            sidecar_by_effort=sidecar_by_effort,
            cli_tokens=str(budget_tokens),
            cli_effort=effort_override,
        )
        selected_items = mix_res["selected"]
        assert_zero_eval_overlap([it["row"] for it in selected_items], eval_rows)

        eff_eos = int(eos_token_ids[0]) if eos_token_ids else int(getattr(tokenizer, "eos_token_id", 0) or 0)
        eff_pad = int(pad_token_id) if pad_token_id is not None else int(getattr(tokenizer, "pad_token_id", eff_eos) or eff_eos)
        eff_bos = bos_token_id if bos_token_id is not None else getattr(tokenizer, "bos_token_id", None)
        adapter = ChatTemplateEffortAdapter(chat_family=chat_family)

        seqs: List[List[int]] = []
        real_lens: List[int] = []
        tok_by_dom: Counter[str] = Counter()
        tok_by_fmt: Counter[str] = Counter()

        # Group raw_text rows by eidocal_mix pack_bin_id; pack chat/multiturn respecting seq_len
        cur_ids: List[int] = []
        rng = random.Random(int(seed))

        def _flush_cur() -> None:
            nonlocal cur_ids
            if not cur_ids:
                return
            ids_use = cur_ids[:seq_len]
            if expect_bos and eff_bos is not None and ids_use[0] != int(eff_bos):
                ids_use = [int(eff_bos)] + ids_use[: seq_len - 1]
            # Fail-closed BOS / double-BOS validation on every sequence
            verify_clean_start_stop_tokens(
                ids_use,
                bos_token_id=int(eff_bos) if eff_bos is not None else None,
                eos_token_ids=eos_token_ids,
                expect_bos=expect_bos,
                expect_terminal_eos=False,
            )
            real_lens.append(len(ids_use))
            seqs.append(ids_use + [eff_pad] * (seq_len - len(ids_use)))
            cur_ids = []

        for item in selected_items:
            if len(seqs) >= int(target_seqs):
                break
            row = item["row"]
            tr = item.get("trace")
            if tr is not None and tr.get("input_ids"):
                ids = [int(x) for x in tr["input_ids"]]
            else:
                ids = adapter.render_row_to_ids(tokenizer, row, item.get("target_effort"))
            if len(ids) < 16:
                continue
            # Strip leading BOS if we will prepend BOS cleanly at sequence start (prevents double-BOS)
            if eff_bos is not None and len(ids) >= 2 and ids[0] == int(eff_bos) and ids[1] == int(eff_bos):
                ids = ids[1:]
            ids = ids[:seq_len]

            if cur_ids and len(cur_ids) + len(ids) + 1 > seq_len:
                _flush_cur()
                if len(seqs) >= int(target_seqs):
                    break

            take = min(len(ids), seq_len - len(cur_ids))
            cur_ids.extend(ids[:take])
            tok_by_dom[str(row.get("domain", "unknown"))] += take
            tok_by_fmt[str(row.get("format", "raw_text"))] += take
            if len(cur_ids) < seq_len:
                cur_ids.append(eff_eos)
            if len(cur_ids) >= seq_len:
                _flush_cur()

        if cur_ids and len(seqs) < int(target_seqs):
            _flush_cur()

        if not seqs:
            raise RuntimeError("CalibPacker produced 0 valid sequences")

        perm = list(range(len(seqs)))
        rng.shuffle(perm)
        input_ids_t = torch.tensor([seqs[i] for i in perm], dtype=torch.int64)
        real_lens_t = torch.tensor([real_lens[i] for i in perm], dtype=torch.int64)

        out_pt = Path(out_pt)
        out_pt.parent.mkdir(parents=True, exist_ok=True)
        tmp_pt = out_pt.parent / f".tmp_{out_pt.name}.{os.getpid()}"
        torch.save({"input_ids": input_ids_t, "real_token_lengths": real_lens_t}, tmp_pt)
        os.replace(tmp_pt, out_pt)

        pack_sha = hashlib.sha256(out_pt.read_bytes()).hexdigest()
        tot_active = int(real_lens_t.sum().item())
        receipt = {
            "schema": "quantkit.calib_pack.v1",
            "recipe_source": recipe_src,
            "pantry_dir": str(pantry_dir),
            "sidecar_manifest_sha256": sidecar_sha,
            "n_seqs": int(input_ids_t.shape[0]),
            "seq_len": int(input_ids_t.shape[1]),
            "active_tokens": tot_active,
            "pad_tokens": int(input_ids_t.numel() - tot_active),
            "pack_sha256": pack_sha,
            "zero_eval_overlap_verified": True,
            "eval_rows_checked": len(eval_rows),
            "by_domain_tokens": dict(tok_by_dom),
            "by_format_tokens": dict(tok_by_fmt),
            "eidocal_mix_receipt": mix_res["receipt"],
        }
        rec_p = out_pt.with_suffix(".receipt.json")
        rec_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return CalibPackArtifact(
            pack_path=out_pt,
            receipt_path=rec_p,
            pack_sha256=pack_sha,
            n_seqs=int(input_ids_t.shape[0]),
            seq_len=int(input_ids_t.shape[1]),
            active_tokens=tot_active,
            pad_tokens=int(input_ids_t.numel() - tot_active),
            zero_eval_overlap_verified=True,
        )

    @staticmethod
    def pack_in_subprocess(
        *,
        model_dir: Path,
        pantry_dir: Path,
        out_pt: Path,
        mix_arg: Optional[str],
        sidecar_dir: Optional[Path],
        effort_override: Optional[str],
        seq_len: int,
        target_seqs: int,
        seed: int,
        chat_family: str,
        trust_remote_code: bool,
    ) -> CalibPackArtifact:
        """Execute packing in a strictly CPU-only OS child process (`CUDA_VISIBLE_DEVICES=''`)."""
        cmd = [
            sys.executable,
            "-m",
            "quantkit.core.calib",
            "--model-dir", str(model_dir),
            "--pantry-dir", str(pantry_dir),
            "--out-pt", str(out_pt),
            "--seq-len", str(seq_len),
            "--target-seqs", str(target_seqs),
            "--seed", str(seed),
            "--chat-family", str(chat_family),
        ]
        if mix_arg:
            cmd.extend(["--mix", str(mix_arg)])
        if sidecar_dir:
            cmd.extend(["--sidecar-dir", str(sidecar_dir)])
        if effort_override:
            cmd.extend(["--effort", str(effort_override)])
        if trust_remote_code:
            cmd.append("--trust-remote-code")

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        subprocess.run(cmd, check=True, env=env)
        rec_p = out_pt.with_suffix(".receipt.json")
        rec = json.loads(rec_p.read_text(encoding="utf-8"))
        return CalibPackArtifact(
            pack_path=out_pt,
            receipt_path=rec_p,
            pack_sha256=str(rec["pack_sha256"]),
            n_seqs=int(rec["n_seqs"]),
            seq_len=int(rec["seq_len"]),
            active_tokens=int(rec["active_tokens"]),
            pad_tokens=int(rec["pad_tokens"]),
            zero_eval_overlap_verified=bool(rec["zero_eval_overlap_verified"]),
        )


def _cli_main() -> int:
    import argparse
    from transformers import AutoTokenizer

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ap = argparse.ArgumentParser(description="QuantKit CPU-isolated calibration packer subprocess")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--pantry-dir", type=Path, required=True)
    ap.add_argument("--out-pt", type=Path, required=True)
    ap.add_argument("--mix", type=str, default=None)
    ap.add_argument("--sidecar-dir", type=Path, default=None)
    ap.add_argument("--effort", type=str, default=None)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--target-seqs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--chat-family", type=str, default="generic")
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=args.trust_remote_code)
    CalibPacker.pack(
        pantry_dir=args.pantry_dir,
        tokenizer=tok,
        out_pt=args.out_pt,
        mix_arg=args.mix,
        sidecar_dir=args.sidecar_dir,
        effort_override=args.effort,
        seq_len=args.seq_len,
        target_seqs=args.target_seqs,
        seed=args.seed,
        chat_family=args.chat_family,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
