#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-Duplication On-Policy Trace Sidecar & Verbatim Mock-Tool Agentic Pipeline (`eidocal-opd`).

Key guarantees (EidoCal-PTQ v1.2.0):
  - Writes strictly zero-duplication per-model sidecars under:
      `v1.2/effort=<none|low|medium|high|max>/{pool,eval}/shard_00000.parquet`
    joining 1:1 on `(row_id, row_sha256)` against `local-inference-lab/eidocal-ptq`.
  - Fail-closed `trace_manifest.json` resume check (model_id, revision, effort, decoding, pantry SHA).
  - Deterministic per-row seed `sha256(f"{base_seed}:{row_id}")`.
  - Token-ID-exact `/v1/completions`: `input_ids = prompt_ids + completion_ids`, storing compact
    `assistant_spans = [(s_1, e_1), ...]` (all prompts, BOS, tools, and prior off-policy assistant
    turns strictly masked 0).
  - Registered `--tool-parser auto|qwen|glm|deepseek|harmony` + deterministic local `MockToolSandbox`
    over bundled read-only `context_files_json` snapshots with verbatim multi-turn token continuity.
  - Hard quality gates: rejects `finish_reason == "length"`, unclosed `<think>`, malformed tool JSON,
    empty outputs, and 3-channel degeneration loops (`nagi-quant` Boundary Law #16).
"""
from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .schema import EFFORT_TIERS, derive_row_seed
from .thinking_adapter import (
    THINKING_ADAPTERS,
    isolate_thinking_and_answer_spans,
    verify_clean_start_stop_tokens,
)

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


# ---------------------------------------------------------------------------
# 1. 3-Channel Degeneration Loop Detector (nagi-quant Boundary Law #16)
# ---------------------------------------------------------------------------

def detect_degeneration_loop(text: str) -> Optional[str]:
    """Return loop reason string if text triggers any of 3 degeneration channels, else None."""
    if not text or not text.strip():
        return "empty_response"

    # Channel 1: Exact 16-gram word repeat (>= 3 occurrences)
    words = re.findall(r"\S+", text)
    if len(words) >= 48:
        seen: Dict[Tuple[str, ...], int] = {}
        for i in range(len(words) - 15):
            ng = tuple(words[i : i + 16])
            c = seen.get(ng, 0) + 1
            seen[ng] = c
            if c >= 3:
                return "loop_16gram_repeat"

    # Channel 2: Short motif / character-block repetition (guarded against ASCII/Markdown divider rules like "---"!)
    tail = text[-16000:] if len(text) > 16000 else text
    for m_motif in re.finditer(r"(.{12,80}?)\1{5,}", tail, re.DOTALL):
        unit = m_motif.group(1).strip()
        if len(set(unit)) >= 3 and any(ch.isalnum() for ch in unit):
            return "loop_short_motif_repeat"

    # Channel 3: Monotonic arithmetic progression spiral (e.g. "Step 1... Step 2... Step 3... Step 25..." or "n=1, n=2, ... n=20")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 12:
        nums_by_template: Dict[str, List[int]] = {}
        for ln in lines[-40:]:
            m = re.search(r"(-?\d+)", ln)
            if not m:
                continue
            tmpl = re.sub(r"-?\d+", "<N>", ln)[:60]
            try:
                nums_by_template.setdefault(tmpl, []).append(int(m.group(1)))
            except ValueError:
                pass
        for tmpl, vals in nums_by_template.items():
            if len(vals) >= 10:
                diffs = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
                if len(set(diffs)) == 1 and diffs[0] != 0:
                    return f"loop_arithmetic_spiral(step={diffs[0]},n={len(vals)})"

    return None


def check_completion_quality(
    text: str,
    *,
    finish_reason: str,
    expect_valid_think: bool = True,
    prompt_opens_think: bool = False,
) -> Optional[str]:
    """Fail-closed quality gate on generated completion. Returns rejection reason or None if PASS.

    When `prompt_opens_think=True` (DeepSeek / Qwen3 / GLM chat templates where
    `add_generation_prompt=True` injects `<think>\\n` into the prompt), a valid completion starts
    inside thinking and closes it first (`n_close == n_open + 1`, with the first `</think>`
    preceding any subsequent `<think>`).
    """
    if finish_reason == "length":
        return "truncated_length_stop"
    if finish_reason not in ("stop", "eos", "tool_calls", ""):
        return f"bad_finish_reason:{finish_reason}"
    if expect_valid_think:
        n_open = text.count(_THINK_OPEN)
        n_close = text.count(_THINK_CLOSE)
        if prompt_opens_think:
            if n_close != n_open + 1:
                return f"unclosed_prompt_think_tag(open={n_open},close={n_close})"
            first_close = text.find(_THINK_CLOSE)
            first_open = text.find(_THINK_OPEN)
            if first_open != -1 and first_open < first_close:
                return "malformed_prompt_think_tag_order"
            rest = text[first_close + len(_THINK_CLOSE) :]
            if rest.count(_THINK_OPEN) != rest.count(_THINK_CLOSE):
                return "unbalanced_subsequent_think_tag"
            if rest.count(_THINK_OPEN) > 0 and rest.rfind(_THINK_OPEN) > rest.rfind(_THINK_CLOSE):
                return "unclosed_think_tag_order"
        else:
            if n_open != n_close:
                return f"unclosed_think_tag(open={n_open},close={n_close})"
            if n_open > 0 and text.rfind(_THINK_OPEN) > text.rfind(_THINK_CLOSE):
                return "unclosed_think_tag_order"
    return detect_degeneration_loop(text)


# ---------------------------------------------------------------------------
# 2. Cross-Family Tool Call Parsers (Strictly for Extracting Tool Args, Never Re-Serializing input_ids!)
# ---------------------------------------------------------------------------

@dataclass
class ParsedToolCall:
    name: str
    arguments: Dict[str, Any]
    call_id: str


def _parse_qwen_tool_calls(text: str) -> List[ParsedToolCall]:
    calls: List[ParsedToolCall] = []
    for i, m in enumerate(re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL)):
        obj = json.loads(m.group(1))
        name = str(obj["name"])
        args = obj.get("arguments", {})
        if isinstance(args, str):
            args = json.loads(args)
        calls.append(ParsedToolCall(name=name, arguments=dict(args), call_id=f"call_{i}"))
    return calls


def _parse_glm_tool_calls(text: str) -> List[ParsedToolCall]:
    calls: List[ParsedToolCall] = []
    for i, m in enumerate(re.finditer(r"<tool_call>([^<\n]+)(.*?)</tool_call>", text, re.DOTALL)):
        name = m.group(1).strip()
        body = m.group(2)
        args: Dict[str, Any] = {}
        for km in re.finditer(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", body, re.DOTALL):
            k = km.group(1).strip()
            v_raw = km.group(2).strip()
            try:
                args[k] = json.loads(v_raw)
            except Exception:
                args[k] = v_raw
        calls.append(ParsedToolCall(name=name, arguments=args, call_id=f"call_{i}"))
    return calls


def _parse_deepseek_tool_calls(text: str) -> List[ParsedToolCall]:
    calls: List[ParsedToolCall] = []
    pat = re.compile(
        r"<｜tool▁call▁begin｜>function<｜tool▁sep｜>([^\n]+)\n```json\s*(\{.*?\})\s*```<｜tool▁call▁end｜>",
        re.DOTALL,
    )
    for i, m in enumerate(pat.finditer(text)):
        calls.append(ParsedToolCall(name=m.group(1).strip(), arguments=json.loads(m.group(2)), call_id=f"call_{i}"))
    return calls


def _parse_harmony_tool_calls(text: str) -> List[ParsedToolCall]:
    calls: List[ParsedToolCall] = []
    pat = re.compile(r"to=functions\.([A-Za-z0-9_.-]+).*?<\|message\|>\s*(\{.*?\})\s*<\|call\|>", re.DOTALL)
    for i, m in enumerate(pat.finditer(text)):
        calls.append(ParsedToolCall(name=m.group(1).strip(), arguments=json.loads(m.group(2)), call_id=f"call_{i}"))
    return calls


TOOL_PARSERS: Dict[str, Callable[[str], List[ParsedToolCall]]] = {
    "qwen": _parse_qwen_tool_calls,
    "glm": _parse_glm_tool_calls,
    "deepseek": _parse_deepseek_tool_calls,
    "harmony": _parse_harmony_tool_calls,
}


def parse_tool_calls(text: str, parser: str = "auto") -> List[ParsedToolCall]:
    """Parse tool calls without mutating raw completion tokens."""
    if parser != "auto":
        if parser not in TOOL_PARSERS:
            raise ValueError(f"Unknown tool parser {parser!r}; valid: auto, {list(TOOL_PARSERS)}")
        return TOOL_PARSERS[parser](text)
    if "<arg_key>" in text:
        return _parse_glm_tool_calls(text)
    if "<｜tool▁call▁begin｜>" in text:
        return _parse_deepseek_tool_calls(text)
    if "to=functions." in text and "<|call|>" in text:
        return _parse_harmony_tool_calls(text)
    if "<tool_call>" in text:
        return _parse_qwen_tool_calls(text)
    return []


# ---------------------------------------------------------------------------
# 3. Deterministic Read-Only Local Mock-Tool Sandbox (`context_files_json`)
# ---------------------------------------------------------------------------

class MockToolSandbox:
    """Deterministic zero-Docker read-only repository sandbox over bundled `context_files_json`."""

    def __init__(self, files: Dict[str, str]) -> None:
        self.files = dict(files)
        self.proposed_patch: Optional[str] = None

    def execute(self, call: ParsedToolCall) -> Tuple[Dict[str, Any], bool]:
        """Execute one tool call locally. Returns (observation_dict, is_terminal)."""
        if call.name == "list_files":
            return {"files": sorted(self.files.keys())}, False

        if call.name == "read_file":
            path = str(call.arguments.get("path", ""))
            if path not in self.files:
                return {"error": "not_in_snapshot", "requested": path, "available_files": sorted(self.files.keys())}, False
            content = self.files[path]
            lines = content.splitlines()
            try:
                raw_start = call.arguments.get("start_line", 1)
                raw_end = call.arguments.get("end_line", len(lines))
                start = max(1, int(1 if raw_start is None else raw_start))
                end = min(len(lines), int(len(lines) if raw_end is None else raw_end))
            except (TypeError, ValueError):
                return {"error": "invalid_line_range", "path": path}, False
            numbered = "\n".join(f"{ln}: {lines[ln - 1]}" for ln in range(start, end + 1))
            return {"path": path, "start_line": start, "end_line": end, "content": numbered}, False

        if call.name == "search_code":
            query = str(call.arguments.get("query", ""))
            if not query:
                return {"error": "empty_query"}, False
            hits = []
            for p, content in sorted(self.files.items()):
                for idx, ln in enumerate(content.splitlines(), 1):
                    if query.lower() in ln.lower():
                        hits.append({"path": p, "line": idx, "text": ln[:200]})
                        if len(hits) >= 25:
                            break
                if len(hits) >= 25:
                    break
            return {"query": query, "hits": hits}, False

        if call.name == "propose_patch":
            patch = str(call.arguments.get("patch", ""))
            if not patch.strip():
                return {"error": "empty_patch"}, False
            self.proposed_patch = patch
            return {"status": "patch_recorded", "bytes": len(patch.encode("utf-8"))}, True

        return {"error": f"unknown_tool:{call.name}", "supported_tools": ["list_files", "read_file", "search_code", "propose_patch"]}, False


def run_verbatim_mock_tool_loop(
    prompt_ids: List[int],
    context_files: Dict[str, str],
    *,
    generate_fn: Callable[[List[int]], Tuple[List[int], str, str]],
    delta_tool_obs_fn: Callable[[List[Tuple[ParsedToolCall, Dict[str, Any]]]], List[int]],
    tool_parser: str = "auto",
    max_agent_turns: int = 6,
    bos_token_id: Optional[int] = None,
    eos_token_ids: Sequence[int] = (),
    expect_bos: bool = True,
    think_open_ids: Optional[Sequence[int]] = None,
    think_close_ids: Optional[Sequence[int]] = None,
    prompt_opens_think: Optional[bool] = None,
) -> Dict[str, Any]:
    """Run deterministic verbatim token-ID multi-turn agentic loop (zero BPE/JSON re-serialization drift!).

    Validates clean BOS/EOS start/stop boundaries and (when `think_open_ids`/`think_close_ids`
    are provided) isolates exact token-level `thinking_spans` and `answer_spans` inside every
    `assistant_span` so OPD/QAD/KLD can weight or audit reasoning and visible answers cleanly.
    Automatically detects prompt-injected `<think>` tokens (`prompt_opens_think=None`).
    """
    if bos_token_id is not None:
        verify_clean_start_stop_tokens(
            prompt_ids, bos_token_id=bos_token_id, expect_bos=expect_bos, expect_terminal_eos=False
        )
    sandbox = MockToolSandbox(context_files)
    running_ids = list(prompt_ids)
    assistant_spans: List[Tuple[int, int]] = []
    turns_log: List[Dict[str, Any]] = []
    parse_retries = 0

    def _turn_prompt_opens_think(ids: Sequence[int]) -> bool:
        if prompt_opens_think is not None:
            return bool(prompt_opens_think)
        if not think_open_ids:
            return False
        ol = len(think_open_ids)
        lo = max(0, len(ids) - ol - 3)
        sub = list(think_open_ids)
        for pos in range(lo, len(ids) - ol + 1):
            if list(ids[pos : pos + ol]) == sub:
                return True
        return False

    def _finalize_ok() -> Dict[str, Any]:
        if bos_token_id is not None or eos_token_ids:
            verify_clean_start_stop_tokens(
                running_ids,
                bos_token_id=bos_token_id,
                eos_token_ids=eos_token_ids,
                expect_bos=expect_bos,
                expect_terminal_eos=bool(eos_token_ids),
            )
        thinking_spans: List[Tuple[int, int]] = []
        answer_spans: List[Tuple[int, int]] = list(assistant_spans)
        if think_open_ids and think_close_ids:
            part = isolate_thinking_and_answer_spans(
                running_ids,
                assistant_spans,
                think_open_ids=think_open_ids,
                think_close_ids=think_close_ids,
                prompt_opens_think=prompt_opens_think,
            )
            thinking_spans = part["thinking_spans"]
            answer_spans = part["answer_spans"]
        return {
            "status": "ok",
            "input_ids": running_ids,
            "assistant_spans": assistant_spans,
            "thinking_spans": thinking_spans,
            "answer_spans": answer_spans,
            "non_pad_tokens": len(running_ids),
            "loss_tokens": sum(e - s for s, e in assistant_spans),
            "thinking_tokens": sum(e - s for s, e in thinking_spans),
            "answer_tokens": sum(e - s for s, e in answer_spans),
            "agent_turns": len(assistant_spans),
            "proposed_patch": sandbox.proposed_patch,
            "turns": turns_log,
        }

    for turn in range(max_agent_turns):
        comp_ids, comp_text, finish_reason = generate_fn(running_ids)
        bad = check_completion_quality(
            comp_text,
            finish_reason=finish_reason,
            prompt_opens_think=_turn_prompt_opens_think(running_ids),
        )
        if bad is not None:
            return {"status": "dropped", "reason": bad, "turn": turn}

        s0 = len(running_ids)
        running_ids.extend(comp_ids)
        s1 = len(running_ids)
        assistant_spans.append((s0, s1))

        try:
            calls = parse_tool_calls(comp_text, parser=tool_parser)
        except Exception as e:
            # Never train/eval on a malformed tool-call turn!
            assistant_spans.pop()
            parse_retries += 1
            if parse_retries > 1:
                return {"status": "dropped", "reason": f"malformed_tool_call:{e}", "turn": turn}
            err_call = ParsedToolCall(name="__parse_error__", arguments={}, call_id="err_0")
            obs_ids = delta_tool_obs_fn([(err_call, {"error": f"malformed_tool_call: {e}"})])
            running_ids.extend(obs_ids)
            turns_log.append({"turn": turn, "parse_error": str(e)})
            continue

        if not calls:
            turns_log.append({"turn": turn, "tool_calls": 0, "terminal": True})
            return _finalize_ok()

        obs_pairs: List[Tuple[ParsedToolCall, Dict[str, Any]]] = []
        terminal = False
        for c in calls:
            obs, is_term = sandbox.execute(c)
            obs_pairs.append((c, obs))
            terminal = terminal or is_term
        turns_log.append({"turn": turn, "tool_calls": len(calls), "terminal": terminal})
        if terminal:
            return _finalize_ok()

        obs_ids = delta_tool_obs_fn(obs_pairs)
        running_ids.extend(obs_ids)

    return {"status": "dropped", "reason": f"exceeded_max_agent_turns({max_agent_turns})"}


# ---------------------------------------------------------------------------
# 4. Fail-Closed Sidecar Manifest Verification
# ---------------------------------------------------------------------------

def validate_or_init_sidecar_manifest(
    sidecar_dir: Path,
    *,
    model_id: str,
    model_revision: str,
    effort: str,
    teacher_license: str,
    sidecar_license: str,
    pantry_manifest_sha256: str,
    decoding: Dict[str, Any],
) -> Dict[str, Any]:
    """Fail-closed resume guard matching v1.1 `generate_onpolicy_traces.py`."""
    if effort not in EFFORT_TIERS:
        raise ValueError(f"Invalid effort {effort!r}; valid: {EFFORT_TIERS}")
    if not teacher_license.strip() or not sidecar_license.strip():
        raise ValueError("Both --teacher-license and --sidecar-license are mandatory (no silent defaults)")

    mp = sidecar_dir / "trace_manifest.json"
    expected = {
        "schema": "eidocal.sidecar.v1.2",
        "model_id": model_id,
        "model_revision": model_revision,
        "teacher_license": teacher_license,
        "sidecar_license": sidecar_license,
        "pantry_manifest_sha256": pantry_manifest_sha256,
    }
    if mp.exists():
        existing = json.loads(mp.read_text(encoding="utf-8"))
        for k, v in expected.items():
            if existing.get(k) != v:
                raise RuntimeError(
                    f"Sidecar resume mismatch on {k!r}: existing={existing.get(k)!r} vs requested={v!r}"
                )
        eff_meta = existing.get("efforts", {}).get(effort)
        if eff_meta is not None and eff_meta.get("decoding") != decoding:
            raise RuntimeError(
                f"Sidecar decoding mismatch for effort={effort!r}: existing={eff_meta.get('decoding')} vs {decoding}"
            )
        existing.setdefault("efforts", {})[effort] = {"decoding": decoding}
        mp.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        return existing

    sidecar_dir.mkdir(parents=True, exist_ok=True)
    manifest = dict(expected)
    manifest["efforts"] = {effort: {"decoding": decoding}}
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="EidoCal-PTQ v1.2.1 OPD sidecar manifest & trace quality CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-manifest", help="Initialize or fail-closed verify trace_manifest.json")
    p_init.add_argument("--sidecar-dir", type=Path, required=True)
    p_init.add_argument("--model-id", required=True)
    p_init.add_argument("--model-revision", required=True)
    p_init.add_argument("--effort", required=True, choices=EFFORT_TIERS)
    p_init.add_argument("--teacher-license", required=True)
    p_init.add_argument("--sidecar-license", required=True)
    p_init.add_argument("--pantry-manifest-sha256", required=True)
    p_init.add_argument("--decoding-json", default="{}")

    p_chk = sub.add_parser("check-completion", help="Run 3-channel loop and thinking-tag gate on a text file or string")
    p_chk.add_argument("--text", type=str, default=None)
    p_chk.add_argument("--file", type=Path, default=None)
    p_chk.add_argument("--finish-reason", default="stop")
    p_chk.add_argument("--prompt-opens-think", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "init-manifest":
        man = validate_or_init_sidecar_manifest(
            args.sidecar_dir,
            model_id=args.model_id,
            model_revision=args.model_revision,
            effort=args.effort,
            teacher_license=args.teacher_license,
            sidecar_license=args.sidecar_license,
            pantry_manifest_sha256=args.pantry_manifest_sha256,
            decoding=json.loads(args.decoding_json),
        )
        print(json.dumps(man, indent=2))
        return 0
    if args.cmd == "check-completion":
        txt = args.text if args.text is not None else (args.file.read_text(encoding="utf-8") if args.file else "")
        reason = check_completion_quality(
            txt,
            finish_reason=args.finish_reason,
            prompt_opens_think=args.prompt_opens_think,
        )
        print(json.dumps({"status": "PASS" if reason is None else "REJECT", "reason": reason}))
        return 0 if reason is None else 2
    return 1


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    raise SystemExit(main())
