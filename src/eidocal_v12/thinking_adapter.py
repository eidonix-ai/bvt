# SPDX-License-Identifier: Apache-2.0
"""Model-Aware Thinking-Tag Adapter & Clean Start/Stop / Label-Span Utilities (`thinking_adapter.py`).

Guarantees clean separation between visible assistant answers and internal reasoning traces
across both PTQ calibration and On-Policy Distillation (`eidocal-opd`) sidecars:

  1. Structured message storage:
       {"role": "assistant", "reasoning_content": "...", "content": "..."}
     Inline `<think>...</think>` (or family-specific thinking wrappers) in upstream datasets are
     parsed and isolated into `reasoning_content` at ingest time, with fail-closed rejection of
     unbalanced/unclosed tags and zero raw chat-template control token leakage in `content`.
  2. Clean start/stop & span isolation for OPD / QAD / KLD:
     Given verbatim `input_ids` and `assistant_spans`, `isolate_thinking_and_answer_spans()`
     computes exact token-level `thinking_spans` and `answer_spans` for any registered model
     family (`deepseek`, `qwen`, `glm`, `harmony`, `generic`) without re-tokenizing or mutating
     `input_ids`, and validates single-BOS / clean-EOS boundaries.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class ThinkingTagSpec:
    family: str
    open_tag: str
    close_tag: str


THINKING_ADAPTERS: Dict[str, ThinkingTagSpec] = {
    "deepseek": ThinkingTagSpec("deepseek", "<think>", "</think>"),
    "qwen": ThinkingTagSpec("qwen", "<think>", "</think>"),
    "glm": ThinkingTagSpec("glm", "<think>", "</think>"),
    "generic": ThinkingTagSpec("generic", "<think>", "</think>"),
    "harmony": ThinkingTagSpec("harmony", "<|channel|>analysis<|message|>", "<|end|>"),
}

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_HARMONY_BLOCK_RE = re.compile(r"<\|channel\|>analysis<\|message\|>(.*?)<\|end\|>", re.DOTALL)


def extract_reasoning_content(
    content: str,
    existing_reasoning: Optional[str] = None,
    *,
    family: str = "auto",
) -> Tuple[Optional[str], str]:
    """Isolate thinking blocks from `content` into `(reasoning_content, clean_content)`.

    Raises `ValueError` on unbalanced/unclosed thinking tags (fail-closed — never silently
    accept truncated reasoning traces!).
    """
    rc_parts: List[str] = []
    if existing_reasoning and str(existing_reasoning).strip():
        rc_parts.append(str(existing_reasoning).strip())

    text = str(content or "")
    has_harmony_marker = (
        "<|channel|>analysis<|message|>" in text
        or "<|channel|>final<|message|>" in text
        or "<|channel|>commentary<|message|>" in text
        or "<|start|>assistant<|channel|>" in text
    )
    use_harmony = (family == "harmony") or (family == "auto" and has_harmony_marker)

    if use_harmony:
        n_open = text.count("<|channel|>analysis<|message|>")
        if n_open > 0:
            matches = list(_HARMONY_BLOCK_RE.finditer(text))
            if len(matches) != n_open:
                raise ValueError(f"Unclosed harmony analysis tag (open={n_open}, matched={len(matches)})")
            for m in matches:
                seg = m.group(1).strip()
                if seg:
                    rc_parts.append(seg)
            text = _HARMONY_BLOCK_RE.sub("", text).strip()
        # Strip Harmony final/commentary channel wrappers even when unanchored or without an analysis block
        text = re.sub(r"(?:<\|start\|>assistant)?<\|channel\|>(?:final|commentary)<\|message\|>", "", text)
        text = re.sub(r"<\|start\|>assistant", "", text)
        text = re.sub(r"<\|return\|>|<\|end\|>", "", text).strip()
    else:
        n_open = text.count("<think>")
        n_close = text.count("</think>")
        if n_open != n_close:
            raise ValueError(f"Unbalanced <think> tags (open={n_open}, close={n_close})")
        if n_open > 0:
            if text.rfind("<think>") > text.rfind("</think>"):
                raise ValueError("Malformed <think>...</think> tag ordering")
            matches = list(_THINK_BLOCK_RE.finditer(text))
            if len(matches) != n_open:
                raise ValueError(f"Nested or malformed <think> tags (open={n_open}, matched={len(matches)})")
            for m in matches:
                seg = m.group(1).strip()
                if seg:
                    rc_parts.append(seg)
            text = _THINK_BLOCK_RE.sub("", text).strip()

    combined_rc = "\n\n".join(rc_parts).strip() if rc_parts else None
    return combined_rc, text.strip()


def normalize_assistant_message_thinking(msg: Dict[str, Any], *, family: str = "auto") -> Dict[str, Any]:
    """Return a clean copy of a chat message with `reasoning_content` cleanly isolated."""
    out = dict(msg)
    if str(out.get("role") or "").strip().lower() != "assistant":
        return out
    rc, clean_c = extract_reasoning_content(
        str(out.get("content") or ""),
        out.get("reasoning_content"),
        family=family,
    )
    out["content"] = clean_c
    if rc:
        out["reasoning_content"] = rc
    else:
        out.pop("reasoning_content", None)
    return out


def _find_subseq(seq: Sequence[int], sub: Sequence[int], start: int, end: int) -> int:
    m = len(sub)
    if m == 0 or end - start < m:
        return -1
    first = sub[0]
    for i in range(start, end - m + 1):
        if seq[i] == first and list(seq[i : i + m]) == list(sub):
            return i
    return -1


def isolate_thinking_and_answer_spans(
    input_ids: Sequence[int],
    assistant_spans: Sequence[Tuple[int, int]],
    *,
    think_open_ids: Sequence[int],
    think_close_ids: Sequence[int],
    include_tags_in_thinking: bool = True,
    prompt_opens_think: Optional[bool] = None,
    allow_unclosed_thinking: bool = False,
) -> Dict[str, List[Tuple[int, int]]]:
    """Partition each `assistant_span` into exact token-level `thinking_spans` and `answer_spans`.

    Operates directly on verbatim `input_ids` (zero re-tokenization drift) so OPD/QAD/KLD can
    apply separate loss weights or diagnostic KLD metrics to thinking tokens vs final-answer tokens.

    Supports BOTH completion-emitted `<think>...</think>` AND prompt-injected `<think>\\n` templates
    (DeepSeek / Qwen3 / GLM where `add_generation_prompt=True` places `think_open_ids` right before
    each assistant span `s`, so the assistant span starts inside thinking and emits `think_close_ids`
    before the visible answer). When `prompt_opens_think` is `None`, auto-detects `think_open_ids`
    within the 4 tokens immediately preceding `s`.

    When `allow_unclosed_thinking=True` (useful for length-capped `finish_reason="length"` OPD/eval
    rollouts), an unclosed thinking block classifies its truncated tail `[start, end)` into
    `thinking_spans` instead of raising `ValueError`.
    """
    thinking_spans: List[Tuple[int, int]] = []
    answer_spans: List[Tuple[int, int]] = []
    open_len = len(think_open_ids)
    close_len = len(think_close_ids)

    for s, e in assistant_spans:
        cursor = int(s)
        end = int(e)
        # Detect whether the chat template injected `think_open_ids` right before this assistant span
        if prompt_opens_think is True:
            starts_in_think = True
        elif prompt_opens_think is False:
            starts_in_think = False
        else:
            lookback_lo = max(0, cursor - open_len - 3)
            starts_in_think = open_len > 0 and _find_subseq(input_ids, think_open_ids, lookback_lo, cursor) >= 0

        if starts_in_think:
            c_pos = _find_subseq(input_ids, think_close_ids, cursor, end)
            if c_pos < 0:
                if allow_unclosed_thinking:
                    if cursor < end:
                        thinking_spans.append((cursor, end))
                    continue
                raise ValueError(
                    f"Unclosed prompt-opened thinking span inside assistant span [{s}, {e}) (missing think_close_ids)"
                )
            after_close = c_pos + close_len
            if include_tags_in_thinking:
                thinking_spans.append((cursor, after_close))
            elif cursor < c_pos:
                thinking_spans.append((cursor, c_pos))
            cursor = after_close

        while cursor < end:
            o_pos = _find_subseq(input_ids, think_open_ids, cursor, end)
            c_stray = _find_subseq(input_ids, think_close_ids, cursor, end)
            if c_stray >= 0 and (o_pos < 0 or c_stray < o_pos):
                raise ValueError(
                    f"Stray think_close_ids at pos {c_stray} without matching open tag in assistant span [{s}, {e})"
                )
            if o_pos < 0:
                if cursor < end:
                    answer_spans.append((cursor, end))
                break
            if o_pos > cursor:
                answer_spans.append((cursor, o_pos))
            after_open = o_pos + open_len
            c_pos = _find_subseq(input_ids, think_close_ids, after_open, end)
            if c_pos < 0:
                if allow_unclosed_thinking:
                    t_lo = o_pos if include_tags_in_thinking else after_open
                    if t_lo < end:
                        thinking_spans.append((t_lo, end))
                    break
                raise ValueError(
                    f"Unclosed thinking token sequence inside assistant span [{s}, {e}) starting at {o_pos}"
                )
            after_close = c_pos + close_len
            if include_tags_in_thinking:
                thinking_spans.append((o_pos, after_close))
            elif after_open < c_pos:
                thinking_spans.append((after_open, c_pos))
            cursor = after_close

    return {
        "assistant_spans": [(int(s), int(e)) for s, e in assistant_spans],
        "thinking_spans": thinking_spans,
        "answer_spans": answer_spans,
    }


def verify_clean_start_stop_tokens(
    input_ids: Sequence[int],
    *,
    bos_token_id: Optional[int],
    eos_token_ids: Sequence[int] = (),
    expect_bos: bool = True,
    expect_terminal_eos: bool = False,
) -> None:
    """Fail-closed check against missing BOS, double BOS, or malformed terminal stop tokens."""
    if not input_ids:
        raise ValueError("Empty input_ids sequence")
    if bos_token_id is not None:
        if expect_bos and int(input_ids[0]) != int(bos_token_id):
            raise ValueError(f"Missing BOS token: expected {bos_token_id} at pos 0, got {input_ids[0]}")
        if not expect_bos and int(input_ids[0]) == int(bos_token_id):
            raise ValueError(f"Unexpected BOS token {bos_token_id} at pos 0 when expect_bos=False")
        if len(input_ids) >= 2 and int(input_ids[0]) == int(bos_token_id) and int(input_ids[1]) == int(bos_token_id):
            raise ValueError(f"Double-BOS bug detected at pos [0, 1] (bos_token_id={bos_token_id})")
    if expect_terminal_eos and eos_token_ids:
        if int(input_ids[-1]) not in {int(x) for x in eos_token_ids}:
            raise ValueError(
                f"Missing terminal EOS/stop token: got {input_ids[-1]}, expected one of {list(eos_token_ids)}"
            )
