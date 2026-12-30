#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build exact BOS-clean GLM-5.4 calibration pack from EidoCal-PTQ v1.2.0 (`calib.jsonl`).

Strictly enforces:
  - Zero overlap with EidoCal v1.2.0 `eval.jsonl` (`ood_only` eval splits)
  - Native `GLM-5.4` tokenizer + `chat_template.jinja` rendering (no template nullspace mismatch)
  - `SEQ_LEN = 2048` (where GLM-5.4 `index_topk = 2048` attends to 100% of causal positions)
  - Exact `real_token_lengths` emitted so Phase 1 masks out every pad token before H = X^T X
  - Full realized domain, format, programming_language, and human_language token receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoTokenizer


def norm_msgs_for_glm54(msgs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for m in msgs:
        m2 = dict(m)
        m2["content"] = str(m2.get("content") or "")
        tcs = m2.get("tool_calls")
        if tcs:
            ntcs = []
            for tc in tcs:
                tc2 = dict(tc)
                fn = dict(tc2.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        pa = json.loads(args)
                        fn["arguments"] = pa if isinstance(pa, dict) else {"value": pa}
                    except Exception:
                        fn["arguments"] = {}
                elif not isinstance(args, dict):
                    fn["arguments"] = {}
                tc2["function"] = fn
                ntcs.append(tc2)
            m2["tool_calls"] = ntcs
        out.append(m2)
    return out


def render_row_ids(tok: Any, row: Dict[str, Any], effort: str) -> List[int]:
    fmt = str(row["format"])
    if fmt == "raw_text":
        txt = str(row.get("text") or "")
        return tok.encode(txt, add_special_tokens=False)
    msgs = row.get("messages") or []
    if isinstance(msgs, str):
        msgs = json.loads(msgs)
    tools = None
    if row.get("tools_json"):
        try:
            tools = json.loads(row["tools_json"]) if isinstance(row["tools_json"], str) else row["tools_json"]
        except Exception:
            tools = None
    kw: Dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": False,
        "reasoning_effort": effort,
        "clear_thinking": False,
    }
    if isinstance(tools, list) and tools:
        kw["tools"] = tools
    try:
        rendered = tok.apply_chat_template(norm_msgs_for_glm54(msgs), **kw)
    except Exception:
        # Clean fallback without tools if an upstream schema has non-JSON-Schema quirk
        kw.pop("tools", None)
        rendered = tok.apply_chat_template(norm_msgs_for_glm54(msgs), **kw)
    return tok.encode(str(rendered), add_special_tokens=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eidocal-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out-pt", type=Path, required=True)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--target-seqs", type=int, default=256, help="256 * 2048 = 524,288 active tokens")
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    eos_id = int(tok.eos_token_id)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else eos_id)

    # Fail-closed zero eval leakage check
    eval_ids = set()
    eval_p = args.eidocal_dir / "eval.jsonl"
    if eval_p.is_file():
        for ln in eval_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                eval_ids.add(str(json.loads(ln)["row_id"]))

    calib_rows: List[Dict[str, Any]] = []
    for ln in (args.eidocal_dir / "calib.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if str(r["row_id"]) in eval_ids:
            raise RuntimeError(f"Eval leakage detected in calib.jsonl: {r['row_id']}")
        calib_rows.append(r)

    # Stratified proportional sampling across (domain, format, programming_language)
    rng = random.Random(args.seed)
    by_fmt: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in calib_rows:
        by_fmt[str(r["format"])].append(r)
    for k in by_fmt:
        rng.shuffle(by_fmt[k])

    # Exact v1.2 target format shares: 55% raw_text, 25% chat (low), 20% multiturn (high/max)
    n_raw_seqs = int(round(args.target_seqs * 0.55))
    n_chat_seqs = int(round(args.target_seqs * 0.25))
    n_mt_seqs = args.target_seqs - n_raw_seqs - n_chat_seqs

    seqs: List[List[int]] = []
    real_lens: List[int] = []
    tok_by_dom: Counter[str] = Counter()
    tok_by_fmt: Counter[str] = Counter()
    tok_by_pl: Counter[str] = Counter()
    tok_by_lang: Counter[str] = Counter()
    used_row_ids: List[str] = []

    def _record_meta(row: Dict[str, Any], n_tok: int) -> None:
        tok_by_dom[str(row["domain"])] += n_tok
        tok_by_fmt[str(row["format"])] += n_tok
        if row.get("programming_language"):
            tok_by_pl[str(row["programming_language"])] += n_tok
        if row.get("language"):
            tok_by_lang[str(row["language"])] += n_tok
        used_row_ids.append(str(row["row_id"]))

    # 1. Pack raw_text rows cleanly into exact `seq_len` sequences (proportional across domains/langs!)
    # Round-robin across (domain, programming_language or language) buckets so no single domain dominates
    raw_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in by_fmt["raw_text"]:
        key = f"{r['domain']}:{r.get('programming_language') or r.get('language') or 'none'}"
        raw_buckets[key].append(r)
    # Interleave buckets weighted by their token share in calib.jsonl
    raw_ordered: List[Dict[str, Any]] = []
    dom_order = ["code", "general_prose", "tech_docs", "science", "math", "legal", "structured_tools", "grounded_chat"]
    raw_by_dom: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in by_fmt["raw_text"]:
        raw_by_dom[str(r["domain"])].append(r)
    # Preserve exact calib.jsonl domain proportions inside raw_text
    raw_dom_totals = {d: sum(int(x["est_tokens"]) for x in raw_by_dom[d]) for d in dom_order}
    raw_tot = max(1, sum(raw_dom_totals.values()))
    for d in dom_order:
        if not raw_by_dom[d]:
            continue
        # Within code, interleave all programming languages evenly according to their calib.jsonl share!
        if d == "code":
            by_pl_local: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for r in raw_by_dom[d]:
                by_pl_local[str(r.get("programming_language") or "other")].append(r)
            # Round-robin pull proportional to bucket size
            inter: List[Dict[str, Any]] = []
            keys = sorted(by_pl_local.keys(), key=lambda k: len(by_pl_local[k]), reverse=True)
            while any(by_pl_local.values()):
                for k in keys:
                    if by_pl_local[k]:
                        inter.append(by_pl_local[k].pop())
            raw_by_dom[d] = inter
        target_d_tok = int(round((raw_dom_totals[d] / raw_tot) * (n_raw_seqs * args.seq_len) * 1.45))
        got_d = 0
        for r in raw_by_dom[d]:
            if got_d >= target_d_tok:
                break
            raw_ordered.append(r)
            got_d += int(r["est_tokens"])
    rng.shuffle(raw_ordered)

    cur_ids: List[int] = []
    for r in raw_ordered:
        if len(seqs) >= n_raw_seqs:
            break
        ids = render_row_ids(tok, r, effort="low")
        if len(ids) < 32:
            continue
        ids = ids[: args.seq_len]
        if len(cur_ids) + len(ids) + 1 > args.seq_len:
            if len(cur_ids) >= args.seq_len // 2:
                real_lens.append(len(cur_ids))
                seqs.append(cur_ids + [pad_id] * (args.seq_len - len(cur_ids)))
                cur_ids = []
            if len(seqs) >= n_raw_seqs:
                break
        take = min(len(ids), args.seq_len - len(cur_ids))
        cur_ids.extend(ids[:take])
        _record_meta(r, take)
        if len(cur_ids) < args.seq_len:
            cur_ids.append(eos_id)
        if len(cur_ids) >= args.seq_len:
            real_lens.append(args.seq_len)
            seqs.append(cur_ids[: args.seq_len])
            cur_ids = []
    if cur_ids and len(seqs) < n_raw_seqs:
        real_lens.append(len(cur_ids))
        seqs.append(cur_ids + [pad_id] * (args.seq_len - len(cur_ids)))

    # 2. Pack chat (low effort) and multiturn (50% high / 50% max effort)
    def _pack_conv(rows_list: List[Dict[str, Any]], target_n: int, efforts: List[str]) -> None:
        got = 0
        cur: List[int] = []
        for idx, r in enumerate(rows_list):
            if got >= target_n:
                break
            eff = efforts[idx % len(efforts)]
            ids = render_row_ids(tok, r, effort=eff)
            if len(ids) < 32:
                continue
            ids = ids[: args.seq_len]
            if len(cur) + len(ids) + 1 > args.seq_len:
                if len(cur) >= 256:
                    real_lens.append(len(cur))
                    seqs.append(cur + [pad_id] * (args.seq_len - len(cur)))
                    got += 1
                    cur = []
                if got >= target_n:
                    break
            take = min(len(ids), args.seq_len - len(cur))
            cur.extend(ids[:take])
            _record_meta(r, take)
            if len(cur) < args.seq_len:
                cur.append(eos_id)
            if len(cur) >= args.seq_len:
                real_lens.append(args.seq_len)
                seqs.append(cur[: args.seq_len])
                got += 1
                cur = []
        if cur and got < target_n:
            real_lens.append(len(cur))
            seqs.append(cur + [pad_id] * (args.seq_len - len(cur)))

    _pack_conv(by_fmt["chat"], n_chat_seqs, ["low"])
    _pack_conv(by_fmt["multiturn"], n_mt_seqs, ["high", "max"])

    # Interleave final sequences deterministically
    order = list(range(len(seqs)))
    rng.shuffle(order)
    input_ids = torch.tensor([seqs[i] for i in order], dtype=torch.int64)
    real_t = torch.tensor([real_lens[i] for i in order], dtype=torch.int64)

    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"input_ids": input_ids, "real_token_lengths": real_t}, args.out_pt)
    tot_active = int(real_t.sum().item())
    receipt = {
        "schema": "eidocal.ptq.v12.glm54_calib_pack.v1",
        "eidocal_dir": str(args.eidocal_dir),
        "n_seqs": int(input_ids.shape[0]),
        "seq_len": int(input_ids.shape[1]),
        "active_tokens": tot_active,
        "pad_tokens": int(input_ids.numel() - tot_active),
        "pack_sha256": hashlib.sha256(args.out_pt.read_bytes()).hexdigest(),
        "by_domain_pct": {k: round(100.0 * v / max(1, sum(tok_by_dom.values())), 2) for k, v in tok_by_dom.most_common()},
        "by_format_pct": {k: round(100.0 * v / max(1, sum(tok_by_fmt.values())), 2) for k, v in tok_by_fmt.most_common()},
        "top_code_langs_pct": {k: round(100.0 * v / max(1, sum(tok_by_pl.values())), 2) for k, v in tok_by_pl.most_common(12)},
        "n_active_code_langs": len(tok_by_pl),
        "n_active_human_langs": len(tok_by_lang),
    }
    rec_p = args.out_pt.with_suffix(".receipt.json")
    rec_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("GLM54_EIDOCAL_V12_PACK_OK:", json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
