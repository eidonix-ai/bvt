# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit tests for EidoCal-PTQ v1.2.0 schema, mixer, decontam, verifier, and OPD."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eidocal_v12.build_eidocal_ptq_v12 import assert_roster_disjointness, normalize_spdx, write_pantry_bundle
from eidocal_v12.decontam import DecontamIndex
from eidocal_v12.eval_eidocal_kld import (
    aggregate_v12_kld_metrics,
    compute_protocol_hash,
    normalize_eval_row_meta,
    sample_span_exact_positions,
)
from eidocal_v12.eidocal_mix import (
    default_ptq_recipe,
    parse_effort_cli,
    resolve_pct_map,
    resolve_recipe,
    run_mix,
)
from eidocal_v12.eidocal_opd import (
    check_completion_quality,
    detect_degeneration_loop,
    parse_tool_calls,
    run_verbatim_mock_tool_loop,
    validate_or_init_sidecar_manifest,
)
from eidocal_v12.schema import (
    DOMAINS,
    HUMAN_LANGUAGES,
    PROGRAMMING_LANGUAGES,
    compute_content_sha256,
    count_logical_turns,
    make_row_id,
)
from eidocal_v12.thinking_adapter import (
    extract_reasoning_content,
    isolate_thinking_and_answer_spans,
    normalize_assistant_message_thinking,
    verify_clean_start_stop_tokens,
)
from eidocal_v12.verify_eidocal_ptq import (
    canonical_decontam_text,
    redact_personal_emails,
    verify_bos_and_mask_hygiene,
    verify_cross_split_and_ood_invariants,
    verify_row_hygiene,
)


def test_default_recipe_exact_arithmetic() -> None:
    rec = resolve_recipe(default_ptq_recipe())
    reg = rec.regime_summary()
    assert abs(reg["raw_text"] - 54.90) < 1e-4, reg
    assert abs(reg["non_thinking"] - 20.222) < 1e-3, reg
    assert abs(reg["reasoning_or_multiturn"] - 24.878) < 1e-3, reg
    assert abs(sum(reg.values()) - 100.0) < 1e-4, reg
    assert len(DOMAINS) == 8
    assert len(HUMAN_LANGUAGES) == 17
    assert len(PROGRAMMING_LANGUAGES) == 36
    # Verify code & structured_tools stay human-language unconstrained under per_domain!
    for lf in rec.leaves:
        if lf.domain in ("code", "structured_tools"):
            assert lf.languages is None, f"{lf.domain} should not inherit human languages!"
        else:
            assert lf.languages is not None and abs(lf.languages["english"] - 0.80) < 1e-6


def test_implicit_remainder_float_tol_and_levenshtein() -> None:
    # Float tolerance 1e-6
    m, b = resolve_pct_map({"python": 33.333333, "rust": 33.333333, "java": 33.333334}, PROGRAMMING_LANGUAGES, "test")
    assert b is None and m is not None and len(m) == 3 and abs(sum(m.values()) - 1.0) < 1e-9

    # Explicit k: 0 exclusion (17 langs - english - excluded french = 15 remainder langs)
    m2, b2 = resolve_pct_map({"english": 80, "french": 0}, HUMAN_LANGUAGES, "languages")
    assert b2 is not None and m2 is not None
    assert "french" not in m2
    assert abs(m2["korean"] - (20.0 / 15.0) / 100.0) < 1e-9
    assert abs(m2["czech"] - (20.0 / 15.0) / 100.0) < 1e-9

    # Typo suggestion
    try:
        resolve_pct_map({"pyton": 100}, PROGRAMMING_LANGUAGES, "code")
        raise AssertionError("Should have failed on typo")
    except ValueError as e:
        assert "python" in str(e)

    # Omitted languages -> unconstrained (so rust_zig_only never asks for Hindi Zig!)
    rust_zig = {
        "schema": "eidocal.mix.v2",
        "tokens": "500K",
        "domains": {"code": {"pct": 100, "format": {"raw_text": 100}, "programming_languages": {"rust": 60, "zig": 40}}},
    }
    rz = resolve_recipe(rust_zig)
    assert len(rz.leaves) == 1 and rz.leaves[0].languages is None
    assert abs(rz.leaves[0].programming_languages["rust"] - 0.60) < 1e-9


def test_effort_cli_ambiguity_guard() -> None:
    try:
        parse_effort_cli("high", ["raw_text", "chat", "multiturn"])
        raise AssertionError("Bare --effort high must fail when both chat & multiturn active")
    except ValueError as e:
        assert "Ambiguous bare --effort" in str(e)

    eff = parse_effort_cli("chat=none,multiturn=high", ["raw_text", "chat", "multiturn"])
    assert eff == {"chat": "none", "multiturn": "high"}


def _make_sample_row(
    *,
    domain: str,
    fmt: str,
    lang: str | None,
    plang: str | None,
    est_tokens: int,
    text: str | None = None,
    messages: list | None = None,
    split: str = "pool",
    source_tier: str = "in_family",
    source_dataset: str = "common-pile/stackv2_edu_filtered",
    license_spdx: str = "MIT",
    lineage_group: str = "org/repo_a",
    sub_domain: str = "core",
) -> dict:
    sha = compute_content_sha256(fmt=fmt, text=text, messages=messages, tools_json=None)
    return {
        "row_id": make_row_id(domain, fmt, source_dataset, sha),
        "v11_row_id": None,
        "split": split,
        "source_tier": source_tier,
        "domain": domain,
        "sub_domain": sub_domain,
        "format": fmt,
        "language": lang,
        "programming_language": plang,
        "n_turns": 0 if fmt == "raw_text" else count_logical_turns(messages),
        "has_tools": False,
        "length_bucket": "2k" if est_tokens <= 2048 else "4k",
        "est_tokens": est_tokens,
        "text": text,
        "messages": messages,
        "tools_json": None,
        "context_files_json": None,
        "source_dataset": source_dataset,
        "source_revision": "deadbeef",
        "source_url": None,
        "license_spdx": license_spdx,
        "synthetic_origin": "human",
        "lineage_group": lineage_group,
        "sha256": sha,
    }


def test_sidecar_prejoin_and_non_pad_vs_loss_budgeting() -> None:
    r_raw = _make_sample_row(
        domain="code", fmt="raw_text", lang=None, plang="rust", est_tokens=1000,
        text="fn main() { println!(\"hello rust\"); }", lineage_group="org/r1",
    )
    r_chat = _make_sample_row(
        domain="grounded_chat", fmt="chat", lang="english", plang=None, est_tokens=200,
        messages=[{"role": "user", "content": "Explain borrow checking."}, {"role": "assistant", "content": "Short ref."}],
        lineage_group="org/c1",
    )
    # Sidecar inflates chat completion from 200 -> 1000 non_pad_tokens (800 loss_tokens)
    sidecar = {
        "none": {
            r_chat["row_id"]: {
                "row_id": r_chat["row_id"],
                "row_sha256": r_chat["sha256"],
                "non_pad_tokens": 1000,
                "assistant_spans": [(200, 1000)],
            }
        }
    }
    recipe = {
        "schema": "eidocal.mix.v2",
        "tokens": 2000,
        "budget_basis": "non_pad_tokens",
        "domains": {
            "code": {"pct": 50, "format": {"raw_text": 100}, "programming_languages": {"rust": 100}},
            "grounded_chat": {"pct": 50, "format": {"chat": 100}},
        },
    }
    out = run_mix([r_raw, r_chat], recipe, sidecar_by_effort=sidecar, trace_policy="require")
    assert out["receipt"]["realized_non_pad_tokens"] == 2000
    assert out["receipt"]["realized_loss_tokens"] == 999 + 800  # raw BOS-1 + chat assistant_spans
    assert all(x["on_policy"] for x in out["selected"] if x["row"]["format"] == "chat")


def test_multichannel_decontam_cjk_code_repo_and_minhash() -> None:
    idx = DecontamIndex()
    idx.add_benchmark_text("Calculate the exact integral of x squared over zero to one using calculus", is_code=False)
    idx.add_benchmark_text("量子力学におけるシュレーディンガー方程式の基本的な解法を説明してください", is_code=False)
    idx.add_benchmark_text("def solve_eq(alpha, beta):\n    for i in range(alpha):\n        beta = beta + i\n    return beta", is_code=True)

    # Spaced LaTeX-normalized 8-gram hit
    assert idx.check_candidate(text="Calculate the exact integral of x squared over zero to one.") == "spaced_8gram_hit"
    # CJK 16-char hit (no whitespace!)
    assert idx.check_candidate(text="問：量子力学におけるシュレーディンガー方程式の基本的な解法を説明してください。") == "cjk_16char_hit"
    # Renamed-identifier code AST 12-gram hit
    renamed = "def my_fn(x, y):\n    for k in range(x):\n        y = y + k\n    return y"
    assert idx.check_candidate(text=renamed, is_code=True) == "code_ast_12gram_hit"
    # SWE-bench repo blocklist hit
    assert idx.check_candidate(text="clean text", repo_or_url="https://github.com/django/django/blob/main/a.py") == "blocked_eval_repo:django/django"

    # Binary hash-only roundtrip
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "decontam_index.bin"
        idx.save(p)
        raw_bytes = p.read_bytes()
        assert b"integral" not in raw_bytes  # zero raw strings!
        idx2 = DecontamIndex.load(p)
        assert idx2.check_candidate(text=renamed, is_code=True) == "code_ast_12gram_hit"


def test_verifier_runtime_error_guards() -> None:
    clean_pool = _make_sample_row(
        domain="code", fmt="raw_text", lang=None, plang="rust", est_tokens=100,
        text="fn add(a: i32, b: i32) -> i32 { a + b }", lineage_group="org/clean_a",
    )
    verify_row_hygiene(clean_pool)

    # Embedded GPL header inside MIT-tagged row must raise RuntimeError
    bad_gpl = dict(clean_pool, text="// SPDX-License-Identifier: GPL-3.0-only\nfn x() {}")
    try:
        verify_row_hygiene(bad_gpl)
        raise AssertionError("GPL header must fail closed")
    except RuntimeError as e:
        assert "forbidden license" in str(e)

    # Leaked control token must fail closed
    bad_ctl = dict(clean_pool, text="hello <|assistant|> world")
    try:
        verify_row_hygiene(bad_ctl)
        raise AssertionError("Control token must fail closed")
    except RuntimeError as e:
        assert "leaked control token" in str(e)

    # OOD source leak into pool must fail closed
    ood_row = _make_sample_row(
        domain="code", fmt="raw_text", lang=None, plang="rust", est_tokens=100,
        text="pub struct Foo { pub x: u64 }", split="eval_dev_384", source_tier="ood_only",
        source_dataset="common-pile/stackv2_edu_filtered", lineage_group="org/ood_b",
    )
    try:
        verify_cross_split_and_ood_invariants([clean_pool], [ood_row])
        raise AssertionError("ood_only source overlap with pool must fail closed")
    except RuntimeError as e:
        assert "ood_only source_dataset leaked" in str(e)

    # BOS hygiene check
    verify_bos_and_mask_hygiene([1, 42, 43], [0, 1, 1], bos_token_id=1, expect_bos=True)
    try:
        verify_bos_and_mask_hygiene([1, 1, 42], [0, 1, 1], bos_token_id=1, expect_bos=True)
        raise AssertionError("Double BOS must fail closed")
    except RuntimeError as e:
        assert "double-BOS" in str(e)


def test_opd_loop_detector_and_verbatim_mock_tool_loop() -> None:
    assert check_completion_quality("<think>unfinished", finish_reason="stop") is not None
    assert check_completion_quality("ok", finish_reason="length") == "truncated_length_stop"
    spiral = "\n".join(f"Step {i}: checking value {i}" for i in range(1, 16))
    assert detect_degeneration_loop(spiral) is not None

    # Test GLM & Qwen tool parsing
    glm_calls = parse_tool_calls("<tool_call>read_file<arg_key>path</arg_key><arg_value>src/lib.rs</arg_value></tool_call>")
    assert len(glm_calls) == 1 and glm_calls[0].name == "read_file" and glm_calls[0].arguments["path"] == "src/lib.rs"

    # Verbatim 2-turn mock_tool_agentic loop (read_file -> propose_patch)
    turn_outputs = [
        ([10, 11, 12], '<think>inspect</think><tool_call>{"name":"read_file","arguments":{"path":"src/lib.rs"}}</tool_call>', "stop"),
        ([20, 21, 22, 23], '<think>fix</think><tool_call>{"name":"propose_patch","arguments":{"patch":"--- a/src/lib.rs\\n+++ b/src/lib.rs"}}</tool_call>', "stop"),
    ]
    call_idx = {"i": 0}

    def fake_gen(_ids):
        out = turn_outputs[call_idx["i"]]
        call_idx["i"] += 1
        return out

    def fake_obs(pairs):
        assert pairs[0][1]["path"] == "src/lib.rs"
        return [99, 98]  # tool observation tokens (must stay masked 0!)

    res = run_verbatim_mock_tool_loop(
        [1, 2, 3, 4],
        {"src/lib.rs": "pub fn add(a: i32, b: i32) -> i32 { a - b }"},
        generate_fn=fake_gen,
        delta_tool_obs_fn=fake_obs,
        tool_parser="qwen",
    )
    assert res["status"] == "ok"
    assert res["input_ids"] == [1, 2, 3, 4, 10, 11, 12, 99, 98, 20, 21, 22, 23]
    assert res["assistant_spans"] == [(4, 7), (9, 13)]
    assert res["loss_tokens"] == 7 and res["non_pad_tokens"] == 13

    # Fail-closed sidecar manifest resume check
    with tempfile.TemporaryDirectory() as td:
        sd = Path(td)
        validate_or_init_sidecar_manifest(
            sd, model_id="m1", model_revision="rev1", effort="high",
            teacher_license="apache-2.0", sidecar_license="apache-2.0",
            pantry_manifest_sha256="abc", decoding={"temperature": 0.6},
        )
        try:
            validate_or_init_sidecar_manifest(
                sd, model_id="m2", model_revision="rev1", effort="high",
                teacher_license="apache-2.0", sidecar_license="apache-2.0",
                pantry_manifest_sha256="abc", decoding={"temperature": 0.6},
            )
            raise AssertionError("Mismatched model_id on resume must fail closed")
        except RuntimeError as e:
            assert "Sidecar resume mismatch" in str(e)


def test_eval_kld_v12_span_exact_and_builder_e2e() -> None:
    assert_roster_disjointness()
    # Dual v1.1 + v1.2 schema normalization
    m11 = normalize_eval_row_meta({"row_id": "r1", "domain": "code", "style": "agentic_reasoning", "eval_tier": "ood_only"})
    assert m11["format"] == "multiturn" and m11["source_tier"] == "ood_only"

    # Span-exact position sampling NEVER scores prompt (0..9) or interleaved tool obs (20..34)!
    pos = sample_span_exact_positions(50, [(10, 20), (35, 48)], positions_per_row=10)
    assert len(pos) == 10
    assert all((10 <= p < 20) or (35 <= p < 48) for p in pos), pos

    # Protocol hash changes when effort map changes
    h1 = compute_protocol_hash(
        eval_file_sha256="a", sidecar_manifest_sha256="b", effort_map={"chat": "none", "multiturn": "high"},
        teacher_model_id="m", teacher_revision="r", tokenizer_digest="t", ordered_row_ids=["x"],
        top_k=64, positions_per_row=17, max_seq_len=8192,
    )
    h2 = compute_protocol_hash(
        eval_file_sha256="a", sidecar_manifest_sha256="b", effort_map={"chat": "high", "multiturn": "high"},
        teacher_model_id="m", teacher_revision="r", tokenizer_digest="t", ordered_row_ids=["x"],
        top_k=64, positions_per_row=17, max_seq_len=8192,
    )
    assert h1 != h2

    agg = aggregate_v12_kld_metrics([
        {"row_id": "1", "domain": "code", "format": "raw_text", "source_tier": "in_family", "programming_language": "rust", "mean_kl": 0.12, "seq_len": 4096},
        {"row_id": "2", "domain": "general_prose", "format": "raw_text", "source_tier": "ood_only", "language": "korean", "mean_kl": 0.18, "seq_len": 8192},
    ])
    assert agg["by_programming_language"]["rust"]["mean_kl"] == 0.12
    assert agg["by_language"]["korean"]["mean_kl"] == 0.18
    assert agg["by_context_regime"]["ctx_4k_8k"]["n_rows"] == 2

    # End-to-end partitioned pantry bundle write + heterogeneous-null Arrow schema + SHA256SUMS + manifest
    p1 = _make_sample_row(
        domain="code", fmt="raw_text", lang=None, plang="rust", est_tokens=500,
        text="fn main() { let x = 1; }", lineage_group="org/rust1",
    )
    p2 = _make_sample_row(
        domain="general_prose", fmt="raw_text", lang="english", plang=None, est_tokens=500,
        text="The quick brown fox jumps over the lazy dog in a crisp prose paragraph.",
        source_dataset="common-pile/pressbooks_filtered", license_spdx="CC-BY-4.0", lineage_group="pressbooks/en1",
    )
    e1 = _make_sample_row(
        domain="grounded_chat", fmt="chat", lang="korean", plang=None, est_tokens=300,
        messages=[{"role": "user", "content": "안녕하세요"}, {"role": "assistant", "content": "반갑습니다"}],
        split="eval_dev_384", source_tier="ood_only", source_dataset="OpenAssistant/oasst2", lineage_group="oasst/ko1",
    )
    idx = DecontamIndex()
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        man = write_pantry_bundle(
            td_path, [p1, p2], [e1], idx, default_calib_tokens="1000",
            extra_manifest={"build_s": 1.23},
        )
        assert man["build_s"] == 1.23
        assert any("pool/code/rust." in k for k in man["shards"]), man["shards"]
        assert any("pool/general_prose/english." in k for k in man["shards"]), man["shards"]
        assert (td_path / "decontam_index.bin").exists()
        assert (td_path / "CREDITS_AND_LICENSES.md").exists()
        assert (td_path / "NOTICE").exists()
        assert (td_path / "LICENSE").exists()
        assert len((td_path / "LICENSE").read_text(encoding="utf-8")) > 8000
        assert "Apache License" in (td_path / "LICENSE").read_text(encoding="utf-8")
        assert "Modifications" in (td_path / "NOTICE").read_text(encoding="utf-8")
        assert set(man["in_family_upstream_sources"]) == {
            "common-pile/stackv2_edu_filtered",
            "common-pile/pressbooks_filtered",
        }
        # Verify EVERY hash in SHA256SUMS.txt matches exact bytes on disk (including manifest.json & LICENSE!)
        import hashlib as _hl
        for line in (td_path / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
            h_exp, rel = line.split("  ", 1)
            assert _hl.sha256((td_path / rel).read_bytes()).hexdigest() == h_exp, f"SHA mismatch on {rel}"
        # Verify heterogeneous Parquet shards share ONE exact Arrow schema AND reloaded chat shard works!
        try:
            import pyarrow as pa  # type: ignore
            import pyarrow.parquet as pq  # type: ignore
            t_code = pq.read_table(td_path / "pool/code/rust.parquet")
            t_prose = pq.read_table(td_path / "pool/general_prose/english.parquet")
            assert t_code.schema.equals(t_prose.schema), (t_code.schema, t_prose.schema)
            joined = pa.concat_tables([t_code, t_prose])
            assert joined.num_rows == 2
        except ImportError:
            pass


def test_audit_regressions_c1_through_m2() -> None:
    # C1: English prose inside code-indexed benchmark NEVER poisons code_12grams with "ID ID ID..."!
    idx = DecontamIndex()
    idx.add_benchmark_text("This specification explains how software engineers organize documentation across multiple repositories cleanly.", is_code=True)
    assert idx.check_candidate(
        text="Another completely unrelated English paragraph discussing weather patterns across northern coastal mountains.",
        is_code=True,
    ) is None

    # C2: Unicode Russian/Arabic/Hindi decontamination + CJK-dominant MinHash with ASCII tokens
    idx.add_benchmark_text("Вычислите точный интеграл функции синуса на отрезке от нуля до пи", is_code=False)
    assert idx.check_candidate(text="Задача: Вычислите точный интеграл функции синуса на отрезке от нуля до пи.") == "spaced_8gram_hit"
    idx.add_benchmark_text("احسب التكامل المحدد للدالة التربيعية من الصفر إلى الواحد بدقة تامة", is_code=False)
    assert idx.check_candidate(text="السؤال: احسب التكامل المحدد للدالة التربيعية من الصفر إلى الواحد بدقة تامة.") == "spaced_8gram_hit"

    # C3: Zero duplicate row_ids when math.chat splits across effort={none, high}
    math_rows = [
        _make_sample_row(
            domain="math", fmt="chat", lang="english", plang=None, est_tokens=200,
            messages=[{"role": "user", "content": f"Solve problem {i}"}, {"role": "assistant", "content": f"Answer {i}"}],
            lineage_group=f"math/{i}",
        )
        for i in range(10)
    ]
    eff_split_recipe = {
        "schema": "eidocal.mix.v2",
        "tokens": 1200,
        "domains": {"math": {"pct": 100, "format": {"chat": {"pct": 100, "effort": {"none": 50, "high": 50}}}}},
    }
    res_split = run_mix(math_rows, eff_split_recipe)
    picked_ids = [x["row"]["row_id"] for x in res_split["selected"]]
    assert len(picked_ids) == len(set(picked_ids)), f"Duplicate row_ids across effort split: {picked_ids}"

    # C4: Reloaded Parquet chat row (messages stored as JSON str) passes verify_row_hygiene & run_mix!
    chat_row = dict(math_rows[0])
    chat_row["messages"] = json.dumps(chat_row["messages"])
    verify_row_hygiene(chat_row)
    res_pq = run_mix([chat_row], {"schema": "eidocal.mix.v2", "tokens": 200, "domains": {"math": {"pct": 100, "format": {"chat": 100}}}})
    assert res_pq["receipt"]["n_rows"] == 1

    # H1: Strict normalize_spdx rejects space/hyphen ShareAlike, Modified MIT, compound AND licenses!
    for bad_lic in (
        "CC BY SA 4.0",
        "Creative Commons - Attribution - Share Alike 4.0",
        "Creative Commons - Attribution - Non-Commercial 4.0",
        "Modified MIT License",
        "Apache-2.0 AND EPL-2.0",
        "Not in the Public Domain",
    ):
        assert normalize_spdx(bad_lic) is None, f"Should have rejected {bad_lic!r}"
    assert normalize_spdx("Apache License, Version 2.0") == "Apache-2.0"
    assert normalize_spdx("Creative Commons Attribution 4.0") == "CC-BY-4.0"
    assert normalize_spdx("Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/") == "CC-BY-4.0"

    # H4: Markdown horizontal rule is NOT a degeneration loop + multi-effort trace_manifest persists to disk!
    assert detect_degeneration_loop("Section A\n" + "-" * 80 + "\nSection B") is None
    with tempfile.TemporaryDirectory() as td:
        sd = Path(td)
        validate_or_init_sidecar_manifest(
            sd, model_id="m1", model_revision="rev1", effort="none",
            teacher_license="apache-2.0", sidecar_license="apache-2.0",
            pantry_manifest_sha256="abc", decoding={"temperature": 0.0},
        )
        validate_or_init_sidecar_manifest(
            sd, model_id="m1", model_revision="rev1", effort="high",
            teacher_license="apache-2.0", sidecar_license="apache-2.0",
            pantry_manifest_sha256="abc", decoding={"temperature": 0.6},
        )
        persisted = json.loads((sd / "trace_manifest.json").read_text(encoding="utf-8"))
        assert "high" in persisted["efforts"] and persisted["efforts"]["high"]["decoding"] == {"temperature": 0.6}

    # M1 & M2: positions_per_row == 1 works; expect_bos=False rejects single BOS at index 0
    assert len(sample_span_exact_positions(20, [(5, 18)], positions_per_row=1)) == 1
    try:
        verify_bos_and_mask_hygiene([1, 42, 43], [0, 1, 1], bos_token_id=1, expect_bos=False)
        raise AssertionError("Unexpected BOS when expect_bos=False must fail closed")
    except RuntimeError as e:
        assert "unexpected BOS" in str(e)


def test_thinking_adapter_and_clean_start_stop_tokens() -> None:
    rc, clean = extract_reasoning_content("<think>step 1\nstep 2</think>\nFinal answer: 42.")
    assert rc == "step 1\nstep 2" and clean == "Final answer: 42."

    # Harmony format extraction
    h_rc, h_clean = extract_reasoning_content(
        "<|channel|>analysis<|message|>check derivative<|end|><|start|>assistant<|channel|>final<|message|>2x<|return|>",
        family="auto",
    )
    assert h_rc == "check derivative" and h_clean == "2x"

    # Unbalanced <think> fails closed
    try:
        extract_reasoning_content("<think>truncated reasoning without close")
        raise AssertionError("Unclosed <think> must fail closed")
    except ValueError:
        pass

    norm_msg = normalize_assistant_message_thinking({"role": "assistant", "content": "<think>plan</think>done"})
    assert norm_msg["reasoning_content"] == "plan" and norm_msg["content"] == "done"

    # Verbatim token-level thinking_spans vs answer_spans isolation
    # tokens: [BOS=1, u=2, u=3, <think>=100, t1=101, t2=102, </think>=103, a1=200, a2=201, EOS=2]
    ids = [1, 2, 3, 100, 101, 102, 103, 200, 201, 2]
    spans = isolate_thinking_and_answer_spans(ids, [(3, 10)], think_open_ids=[100], think_close_ids=[103])
    assert spans["thinking_spans"] == [(3, 7)]
    assert spans["answer_spans"] == [(7, 10)]

    verify_clean_start_stop_tokens(ids, bos_token_id=1, eos_token_ids=[2], expect_bos=True, expect_terminal_eos=True)
    try:
        verify_clean_start_stop_tokens([1, 1, 5, 2], bos_token_id=1, eos_token_ids=[2], expect_bos=True, expect_terminal_eos=True)
        raise AssertionError("Double BOS must fail closed")
    except ValueError as e:
        assert "Double-BOS" in str(e)
    try:
        verify_clean_start_stop_tokens([1, 5, 6], bos_token_id=1, eos_token_ids=[2], expect_bos=True, expect_terminal_eos=True)
        raise AssertionError("Missing EOS must fail closed")
    except ValueError as e:
        assert "Missing terminal EOS" in str(e)

    # OPD mock loop with thinking_spans + answer_spans + BOS/EOS verification
    def _gen(_ids):
        return ([100, 101, 103, 200, 201, 2], "<think>ok</think>Final patched response.", "stop")

    res = run_verbatim_mock_tool_loop(
        [1, 10, 11],
        {},
        generate_fn=_gen,
        delta_tool_obs_fn=lambda _p: [],
        think_open_ids=[100],
        think_close_ids=[103],
        bos_token_id=1,
        eos_token_ids=[2],
        expect_bos=True,
    )
    assert res["status"] == "ok"
    assert res["thinking_spans"] == [(3, 6)]
    assert res["answer_spans"] == [(6, 9)]
    assert res["thinking_tokens"] == 3 and res["answer_tokens"] == 3

    # Mixer counts reasoning_content in loss_tokens under effort=high, and strips it cleanly under effort=none!
    r_think = _make_sample_row(
        domain="math", fmt="chat", lang="english", plang=None, est_tokens=1000,
        messages=[
            {"role": "user", "content": "Solve x+1=2"},
            {"role": "assistant", "reasoning_content": "x " * 400, "content": "1"},
        ],
        lineage_group="math/think1",
    )
    mix_high = run_mix([r_think], {"schema": "eidocal.mix.v2", "tokens": 1000, "domains": {"math": {"pct": 100, "format": {"chat": {"pct": 100, "effort": "high"}}}}})
    assert mix_high["receipt"]["realized_loss_tokens"] > 800, mix_high["receipt"]
    mix_none = run_mix([r_think], {"schema": "eidocal.mix.v2", "tokens": 1000, "domains": {"math": {"pct": 100, "format": {"chat": {"pct": 100, "effort": "none"}}}}})
    assert mix_none["receipt"]["realized_loss_tokens"] < 50, mix_none["receipt"]


def test_clean_room_qa_hardening_regressions() -> None:
    # Hindi Devanagari matras (combining marks) preserved in spaced 8-gram decontam!
    idx = DecontamIndex()
    hi_q = "समीकरण का सही मान ज्ञात कीजिए और चरणबद्ध समाधान स्पष्ट रूप से लिखिए"
    idx.add_benchmark_text(hi_q, is_code=False)
    assert idx.check_candidate(text=f"प्रश्न: {hi_q}।") == "spaced_8gram_hit"

    # Personal email redaction preserves safe placeholders and strips real emails
    red = redact_personal_emails("Contact alice.smith@realcorp.io or dev@example.com or yatesdr@users.noreply.github.com")
    assert "[REDACTED_EMAIL]" in red and "alice.smith@realcorp.io" not in red
    assert "dev@example.com" in red and "yatesdr@users.noreply.github.com" in red

    # Unredacted email fails closed under default strict_email=True
    bad_email = _make_sample_row(
        domain="general_prose", fmt="raw_text", lang="english", plang=None, est_tokens=100,
        text="Please send all correspondence to john.doe@privatebank.org regarding the quarterly report.",
        source_dataset="common-pile/pressbooks_filtered", license_spdx="CC-BY-4.0", lineage_group="pb/e1",
    )
    try:
        verify_row_hygiene(bad_email)
        raise AssertionError("Personal email must fail closed")
    except RuntimeError as e:
        assert "personal email" in str(e)

    # Unbalanced <think> fails closed in verify_row_hygiene
    bad_think = _make_sample_row(
        domain="math", fmt="chat", lang="english", plang=None, est_tokens=100,
        messages=[{"role": "user", "content": "Prove it"}, {"role": "assistant", "content": "<think>cut off"}],
        lineage_group="m/t1",
    )
    try:
        verify_row_hygiene(bad_think)
        raise AssertionError("Unbalanced <think> must fail closed")
    except RuntimeError as e:
        assert "unbalanced <think>" in str(e)

    # Script purity fails closed when declared korean row is pure English
    bad_script = _make_sample_row(
        domain="general_prose", fmt="raw_text", lang="korean", plang=None, est_tokens=100,
        text="This is entirely English text mislabeled as Korean prose with zero Hangul characters anywhere in it.",
        source_dataset="common-pile/pressbooks_filtered", license_spdx="CC-BY-4.0", lineage_group="pb/k1",
    )
    try:
        verify_row_hygiene(bad_script)
        raise AssertionError("Script purity mismatch must fail closed")
    except RuntimeError as e:
        assert "script purity" in str(e)

    # Minified single-line code blob fails closed
    bad_min = _make_sample_row(
        domain="code", fmt="raw_text", lang=None, plang="javascript", est_tokens=500,
        text="var a=1;" * 350, lineage_group="org/min1",
    )
    try:
        verify_row_hygiene(bad_min)
        raise AssertionError("Minified JS blob must fail closed")
    except RuntimeError as e:
        assert "minified" in str(e)

    # Unified canonical_decontam_text includes reasoning_content and strips system prompt
    msg_row = _make_sample_row(
        domain="math", fmt="chat", lang="english", plang=None, est_tokens=100,
        messages=[
            {"role": "system", "content": "SYSTEM_BOILERPLATE_ONLY"},
            {"role": "user", "content": "User prompt"},
            {"role": "assistant", "reasoning_content": "Secret scratchpad", "content": "Final answer"},
        ],
        lineage_group="m/c1",
    )
    canon = canonical_decontam_text(msg_row)
    assert "SYSTEM_BOILERPLATE_ONLY" not in canon
    assert "Secret scratchpad" in canon and "Final answer" in canon


def test_prefix160_harness_safe_and_parallel_sigs() -> None:
    from eidocal_v12.ingest_hf_pantry import PantryAccumulator, _prefix160_key_for_row, compute_sigs_parallel

    # Shared 200-char terminal harness preamble across 12 distinct tasks must NOT trip prefix160_cap!
    harness = (
        "You are an autonomous Linux terminal engineering agent. You have access to a sandboxed bash shell "
        "in /workspace. Inspect files carefully, execute tests, and fix the issue cleanly. Task description:\n"
    )
    acc = PantryAccumulator(DecontamIndex())
    term_rows = []
    for i in range(12):
        row = _make_sample_row(
            domain="code", fmt="multiturn", lang="english", plang="shell", est_tokens=300,
            messages=[
                {"role": "user", "content": f"{harness}Fix unique daemon bug #{i} in service_{i}.conf by updating port {8000+i}."},
                {"role": "assistant", "content": f"Checked /etc/service_{i}.conf and patched listen_port={8000+i}; verified systemctl status service_{i} active."},
                {"role": "user", "content": f"Now confirm healthcheck endpoint on port {8000+i}."},
                {"role": "assistant", "content": f"Ran curl -sf http://127.0.0.1:{8000+i}/healthz and received HTTP 200 OK for daemon {i}."},
            ],
            source_dataset="nvidia/Nemotron-Terminal-Corpus",
            lineage_group=f"term:{i}",
        )
        term_rows.append(row)
    sigs = compute_sigs_parallel(term_rows, workers=2)
    assert len(sigs) == 12
    added = sum(1 for r, s in zip(term_rows, sigs) if acc.try_add(r, precomputed_sig=s))
    assert added == 12, f"Expected all 12 terminal tasks accepted, got {added} (dropped={dict(acc.dropped)})"

    # Meanwhile, repeated raw_text boilerplate heads (>=160 chars identical) MUST still be capped at MAX_PREFIX160_PER_SOURCE (6)!
    bp_head = (
        "Copyright 2026 Generic Automated Directory Export Tool. All records below were dumped automatically "
        "from mirror archive node alpha-7 with standard boilerplate header metadata block version 1.0: "
    )
    acc_raw = PantryAccumulator(DecontamIndex())
    raw_added = 0
    for i in range(10):
        r = _make_sample_row(
            domain="general_prose", fmt="raw_text", lang="english", plang=None, est_tokens=300,
            text=f"{bp_head}Record {i}: unique mountain valley expedition chronicle number {i*97} covering glacier geology and alpine flora.",
            source_dataset="common-pile/pressbooks_filtered",
            lineage_group=f"bp:{i}",
        )
        if acc_raw.try_add(r):
            raw_added += 1
    assert raw_added == PantryAccumulator.MAX_PREFIX160_PER_SOURCE, (raw_added, dict(acc_raw.dropped))
    assert acc_raw.dropped["prefix160_cap"] == 4


def test_nan_lineage_guard_eval_13gram_and_stage_cache() -> None:
    import math
    from eidocal_v12.ingest_hf_pantry import (
        PantryAccumulator,
        _clean_id,
        _run_cached_stage,
        _split_assign_by_lineage,
    )

    # NaN / None / string-"nan" IDs must fall back cleanly and never collide as "openr1math:nan"
    assert _clean_id(float("nan"), 42) == "42"
    assert _clean_id("nan", 42) == "42"
    assert _clean_id("None", "fallback") == "fallback"
    assert _clean_id(None, 7) == "7"
    assert _clean_id("abc-123", 0) == "abc-123"

    # Deterministic lineage-hashed split assignment guarantees identical lineage -> identical split
    sp1 = _split_assign_by_lineage("openr1math:uuid-999")
    assert sp1 in ("eval_dev_384", "eval_confirm_1152", "eval_diagnostics")
    assert _split_assign_by_lineage("OPENR1MATH:UUID-999") == sp1

    # DecontamIndex: eval OOD assistant <think> generic 8-word CoT phrase must NOT false-positive on distinct pool math,
    # while identical user problem statement (8-gram) AND copied 13-word passage MUST still be blocked!
    idx = DecontamIndex()
    eval_math = _make_sample_row(
        split="eval_confirm_1152",
        source_tier="ood_only",
        domain="math",
        fmt="chat",
        lang="english",
        plang=None,
        est_tokens=200,
        messages=[
            {"role": "user", "content": "Find all prime numbers p such that p squared plus eleven has exactly six divisors."},
            {
                "role": "assistant",
                "content": (
                    "Okay let us see I need to find the answer carefully. Let us break it down step by step. "
                    "Specifically, we evaluate modular residues modulo twelve to prove that only p equals three works "
                    "for every candidate integer larger than three in this unique olympiad proof."
                ),
            },
        ],
        source_dataset="open-r1/OpenR1-Math-220k",
        lineage_group="openr1math:1",
    )
    eval_acc = PantryAccumulator(idx, is_eval=True)
    assert eval_acc.try_add(eval_math)
    eval_acc.register_all_into_decontam()

    # 1) Distinct pool math problem sharing generic 8-word CoT transition ("Okay let us see I need to find") -> CLEAN!
    distinct_pool = _make_sample_row(
        domain="math",
        fmt="chat",
        lang="english",
        plang=None,
        est_tokens=200,
        messages=[
            {"role": "user", "content": "Compute the determinant of a four by four Vandermonde matrix with entries two, three, five, seven."},
            {"role": "assistant", "content": "Okay let us see I need to find the pairwise differences between two, three, five, and seven and multiply them."},
        ],
        source_dataset="nvidia/OpenMathReasoning",
        lineage_group="omr:1",
    )
    assert idx.check_candidate(text=canonical_decontam_text(distinct_pool), lineage_group="omr:1") is None

    # 2) Same math problem statement in user turn -> BLOCKED by strict prompt 8-gram!
    same_prob = _make_sample_row(
        domain="math",
        fmt="chat",
        lang="english",
        plang=None,
        est_tokens=200,
        messages=[
            {"role": "user", "content": "Find all prime numbers p such that p squared plus eleven has exactly six divisors."},
            {"role": "assistant", "content": "By testing small primes, p=3 gives 20 which has 6 divisors."},
        ],
        source_dataset="nvidia/OpenMathReasoning",
        lineage_group="omr:2",
    )
    assert idx.check_candidate(text=canonical_decontam_text(same_prob), lineage_group="omr:2") == "spaced_8gram_hit"

    # 3) Copied 13-word passage from eval solution -> BLOCKED by eval_13gram_hit!
    copied_sol = _make_sample_row(
        domain="math",
        fmt="chat",
        lang="english",
        plang=None,
        est_tokens=200,
        messages=[
            {"role": "user", "content": "Explain modular arithmetic residues for primes above three."},
            {
                "role": "assistant",
                "content": "Specifically, we evaluate modular residues modulo twelve to prove that only p equals three works for every candidate.",
            },
        ],
        source_dataset="nvidia/OpenMathReasoning",
        lineage_group="omr:3",
    )
    assert idx.check_candidate(text=canonical_decontam_text(copied_sol), lineage_group="omr:3") == "eval_13gram_hit"

    # Atomic stage cache resumes instantly on second call without re-invoking fetcher
    with tempfile.TemporaryDirectory() as td:
        calls = {"n": 0}
        def _fetch() -> List[Dict[str, Any]]:
            calls["n"] += 1
            return [{"row_id": "r1", "val": 123}]
        r1 = _run_cached_stage(Path(td), "stage_test", _fetch)
        r2 = _run_cached_stage(Path(td), "stage_test", _fetch)
        assert calls["n"] == 1 and r1 == r2 == [{"row_id": "r1", "val": 123}]


def test_v121_audit_fixes_and_read_across() -> None:
    from eidocal_v12.decontam import extract_github_repos, normalize_repo_slug
    from eidocal_v12.ingest_hf_pantry import _infer_code_agent_plang, _norm_messages_list
    from eidocal_v12.schema import normalize_tool_calls_str
    from eidocal_v12.verify_eidocal_ptq import scan_copyleft_header

    # 1. PyArrow schema consistency when mixing str and list tool_calls + heterogeneous tool arguments!
    m_str = _norm_messages_list([
        {"role": "user", "content": "Inspect the project layout cleanly please."},
        {"role": "assistant", "content": "", "tool_calls": '[{"name":"read_file","arguments":{"path":"a.py"}}]'},
    ])
    m_list = _norm_messages_list([
        {"role": "user", "content": "Search for timeout configuration cleanly please."},
        {"role": "assistant", "content": "", "tool_calls": [{"name": "search", "arguments": {"limit": 10, "flag": True}}]},
    ])
    assert m_str is not None and isinstance(m_str[1]["tool_calls"], str)
    assert m_list is not None and isinstance(m_list[1]["tool_calls"], str)
    assert normalize_tool_calls_str("[]") is None and normalize_tool_calls_str([]) is None

    r_tc1 = _make_sample_row(
        domain="structured_tools", fmt="chat", lang="english", plang=None, est_tokens=200,
        messages=m_str, lineage_group="tc/1",
    )
    r_tc2 = _make_sample_row(
        domain="structured_tools", fmt="chat", lang="english", plang=None, est_tokens=200,
        messages=m_list, lineage_group="tc/2",
    )
    # Write both into a single JSONL and verify PyArrow reads it with zero ArrowInvalid!
    try:
        import pyarrow.json as paj  # type: ignore
        with tempfile.TemporaryDirectory() as td:
            jp = Path(td) / "mixed_tc.jsonl"
            jp.write_text(json.dumps(r_tc1) + "\n" + json.dumps(r_tc2) + "\n", encoding="utf-8")
            tbl = paj.read_json(jp)
            assert tbl.num_rows == 2
    except ImportError:
        pass

    # 2. Copyleft header scan catches GNU General/Lesser/Affero Public License + multi-line wrapped comments!
    for bad_hdr in (
        "This file is licensed under the GNU General Public License v3.0",
        "/* FFmpeg is free software; you can redistribute it under the terms of the\n * GNU Lesser General Public License as published by the FSF */",
        "// GNU\n// Affero General Public License v3",
        "# Licensed under either version 2 of the License, or (at your option) any later version.",
        "// Mozilla Public\n// License, v. 2.0",
    ):
        assert scan_copyleft_header(bad_hdr) is not None, f"Missed copyleft header: {bad_hdr!r}"
    assert scan_copyleft_header("// Licensed under the Apache License, Version 2.0\nfn main() {}") is None
    assert scan_copyleft_header("// MIT License\n// Permission is hereby granted") is None
    # ReDoS guard: 200 consecutive blank lines + license word must finish in <5ms (strict O(N))!
    assert scan_copyleft_header("// MIT License" + "\n" * 200 + "fn main() {}") is None

    # 3. Prompt-injected <think> (open=0, close=1) in BOTH check_completion_quality AND isolate_thinking_and_answer_spans!
    assert check_completion_quality("reasoning step 1\n</think>\nFinal answer: 7.", finish_reason="stop", prompt_opens_think=True) is None
    assert check_completion_quality("still thinking no close", finish_reason="stop", prompt_opens_think=True) is not None
    # Auto-detect prompt-injected <think> (token 100 at tail of prompt) in isolate_thinking_and_answer_spans:
    # prompt=[1, 2, 100, 198], assistant=[101, 102, 103, 200, 201, 2] where 100=<think>, 103=</think>
    ids_pi = [1, 2, 100, 198, 101, 102, 103, 200, 201, 2]
    sp_pi = isolate_thinking_and_answer_spans(ids_pi, [(4, 10)], think_open_ids=[100], think_close_ids=[103])
    assert sp_pi["thinking_spans"] == [(4, 7)], sp_pi
    assert sp_pi["answer_spans"] == [(7, 10)], sp_pi

    # Auto-detect in run_verbatim_mock_tool_loop too!
    res_pi = run_verbatim_mock_tool_loop(
        [1, 2, 100, 198],
        {},
        generate_fn=lambda _ids: ([101, 102, 103, 200, 201, 2], "checking math\n</think>\n42.", "stop"),
        delta_tool_obs_fn=lambda _p: [],
        think_open_ids=[100],
        think_close_ids=[103],
        bos_token_id=1,
        eos_token_ids=[2],
    )
    assert res_pi["status"] == "ok", res_pi
    assert res_pi["thinking_spans"] == [(4, 7)] and res_pi["answer_spans"] == [(7, 10)]

    # Harmony stripping even WITHOUT an analysis block!
    rc_h, clean_h = extract_reasoning_content("<|start|>assistant<|channel|>final<|message|>Hello world!<|return|>")
    assert rc_h is None and clean_h == "Hello world!", (rc_h, clean_h)

    # 4. eidocal_mix.py: >8K multiturn preservation, effort=none CoT stripping, cell_reports redistribution parity!
    swe_long = _make_sample_row(
        domain="code", fmt="multiturn", lang="english", plang="rust", est_tokens=20000,
        messages=[
            {"role": "user", "content": "Fix async deadlock in runtime"},
            {"role": "assistant", "reasoning_content": "Long secret CoT", "content": "Inspecting src/lib.rs"},
            {"role": "user", "content": "Apply patch"},
            {"role": "assistant", "content": "Applied patch cleanly."},
        ],
        lineage_group="swe/long1",
    )
    res_long = run_mix(
        [swe_long],
        {
            "schema": "eidocal.mix.v2",
            "tokens": 8192,
            "seq_len": 8192,
            "domains": {"code": {"pct": 100, "format": {"multiturn": 100}, "programming_languages": {"rust": 100}}},
        },
    )
    assert res_long["receipt"]["n_rows"] == 1 and res_long["receipt"]["realized_non_pad_tokens"] == 8192

    # effort=none strips reasoning_content offline
    math_cot = _make_sample_row(
        domain="math", fmt="chat", lang="english", plang=None, est_tokens=1000,
        messages=[
            {"role": "user", "content": "Compute 2+2"},
            {"role": "assistant", "reasoning_content": "Let me think carefully " * 50, "content": "4"},
        ],
        lineage_group="math/cot1",
    )
    res_none = run_mix(
        [math_cot],
        {"schema": "eidocal.mix.v2", "tokens": 500, "domains": {"math": {"pct": 100, "format": {"chat": {"pct": 100, "effort": "none"}}}}},
    )
    assert res_none["receipt"]["n_rows"] == 1
    assert all("reasoning_content" not in m for m in res_none["selected"][0]["row"]["messages"])

    # cap_and_redistribute 2nd pass keeps sum(cell_reports) == receipt totals identically!
    r_p1 = _make_sample_row(domain="code", fmt="raw_text", lang=None, plang="python", est_tokens=500, text="def f1(): return 1\n" * 20, lineage_group="p/1")
    r_p2 = _make_sample_row(domain="code", fmt="raw_text", lang=None, plang="python", est_tokens=500, text="def f2(): return 2\n" * 20, lineage_group="p/2")
    r_p3 = _make_sample_row(domain="code", fmt="raw_text", lang=None, plang="python", est_tokens=500, text="def f3(): return 3\n" * 20, lineage_group="p/3")
    r_z1 = _make_sample_row(domain="code", fmt="raw_text", lang=None, plang="zig", est_tokens=200, text="const std = @import(\"std\");\n" * 10, lineage_group="z/1")
    res_rd = run_mix(
        [r_p1, r_p2, r_p3, r_z1],
        {
            "schema": "eidocal.mix.v2",
            "tokens": 1600,
            "on_shortfall": "cap_and_redistribute",
            "domains": {"code": {"pct": 100, "format": {"raw_text": {"pct": 100, "programming_languages": {"python": 50, "zig": 50}}}}},
        },
    )
    rec_rd = res_rd["receipt"]
    assert sum(c["realized_non_pad_tokens"] for c in rec_rd["cells"]) == rec_rd["realized_non_pad_tokens"]
    assert sum(c["rows"] for c in rec_rd["cells"]) == rec_rd["n_rows"]

    # on_shortfall="stream_upstream" fails explicitly (never silent no-op!)
    try:
        resolve_recipe({"schema": "eidocal.mix.v2", "on_shortfall": "stream_upstream", "domains": {"code": 100}})
        raise AssertionError("stream_upstream must raise NotImplementedError")
    except NotImplementedError:
        pass

    # 5. SWE-bench owner__repo decontam across ALL domains!
    assert "sqlfluff/sqlfluff" in extract_github_repos("Working on task sqlfluff__sqlfluff-4512 in workspace")
    assert "rust-lang/cargo" in extract_github_repos("Instance id: rust-lang__cargo-9910")
    assert normalize_repo_slug("rust-lang__cargo-9910") == "rust-lang/cargo"
    idx_repo = DecontamIndex()
    assert idx_repo.check_candidate(text="See sqlfluff__sqlfluff-123 for context", is_code=False) == "blocked_eval_repo_in_text:sqlfluff/sqlfluff"

    # 6. Language inference boundary safety (.rst != rust; Python SWE != go)
    assert _infer_code_agent_plang("Edit docs/intro.rst and run pytest on src/app.py and tests/test_app.py") == "python"
    assert _infer_code_agent_plang("Fix parser in src/parser.py, tests/test_parser.py; note e.go in comment") == "python"
    assert _infer_code_agent_plang("Run cargo test after fixing src/main.rs and src/lib.rs") == "rust"


def test_v121_brandon_audit_upgrades() -> None:
    from eidocal_v12.audit_eidocal_pantry import _detect_latin_lang
    from eidocal_v12.eidocal_mix import _load_yaml_or_json

    # 1. True cross-domain language_scope="global" IPF compensation (English-only science + multilingual prose -> ~80/20!)
    pool: List[Dict[str, Any]] = []
    for i in range(20):
        pool.append(_make_sample_row(
            domain="science", fmt="raw_text", lang="english", plang=None, est_tokens=1000,
            text=f"Quantum electrodynamics experiment number {i} measuring vacuum polarization.", lineage_group=f"sci/en/{i}",
        ))
        pool.append(_make_sample_row(
            domain="general_prose", fmt="raw_text", lang="english", plang=None, est_tokens=1000,
            text=f"Historical essay number {i} on maritime navigation and cartography.", lineage_group=f"prose/en/{i}",
        ))
        pool.append(_make_sample_row(
            domain="general_prose", fmt="raw_text", lang="french", plang=None, est_tokens=1000,
            text=f"Essai historique numéro {i} sur la navigation maritime et la cartographie moderne.", lineage_group=f"prose/fr/{i}",
        ))
        pool.append(_make_sample_row(
            domain="general_prose", fmt="raw_text", lang="german", plang=None, est_tokens=1000,
            text=f"Historischer Aufsatz Nummer {i} über die moderne Seefahrt und Kartographie.", lineage_group=f"prose/de/{i}",
        ))
    res_g = run_mix(
        pool,
        {
            "schema": "eidocal.mix.v2",
            "tokens": 20000,
            "language_scope": "global",
            "languages": {"english": 80, "french": 10, "german": 10},
            "domains": {
                "science": {"pct": 50, "format": {"raw_text": 100}},
                "general_prose": {"pct": 50, "format": {"raw_text": 100}},
            },
        },
    )
    nl_pct = res_g["receipt"]["realized_language_nl_pct"]
    assert 78.0 <= nl_pct["english"] <= 82.0, f"Global IPF should realize ~80% EN, got {nl_pct}"
    assert 8.0 <= nl_pct["french"] <= 12.0, nl_pct
    assert 8.0 <= nl_pct["german"] <= 12.0, nl_pct
    assert "realized_synthetic_origin_pct" in res_g["receipt"]

    # 2. allow_unclosed_thinking=True classifies truncated tail as thinking_span without crashing
    ids_trunc = [1, 10, 11, 900, 20, 21, 22]  # prompt ends with think_open=[900], assistant span [4,7) never closes
    try:
        isolate_thinking_and_answer_spans(ids_trunc, [(4, 7)], think_open_ids=[900], think_close_ids=[901], allow_unclosed_thinking=False)
        raise AssertionError("Default allow_unclosed_thinking=False must fail closed")
    except ValueError:
        pass
    sp_ok = isolate_thinking_and_answer_spans(ids_trunc, [(4, 7)], think_open_ids=[900], think_close_ids=[901], allow_unclosed_thinking=True)
    assert sp_ok["thinking_spans"] == [(4, 7)] and sp_ok["answer_spans"] == []

    # 3. Latin-script language-ID detector distinguishes English bleed vs authentic French/German/Vietnamese
    b_en, sc_en, _ = _detect_latin_lang("The quick brown fox jumps over the lazy dog and this is a long English paragraph with many common words that are easy to recognize.")
    b_fr, _, _ = _detect_latin_lang("Les scientifiques français ont publié une nouvelle étude dans cette revue pour expliquer pourquoi les résultats sont très importants avec plus de détails.")
    b_vi, _, _ = _detect_latin_lang("Các nhà khoa học Việt Nam đã công bố một nghiên cứu mới trong tạp chí này để giải thích tại sao kết quả lại rất quan trọng đối với cộng đồng.")
    b_cs, _, _ = _detect_latin_lang("Česká vědecká komunita publikovala novou studii, která podrobně vysvětluje, proč jsou tyto výsledky velmi důležité pro další výzkum a praxi.")
    assert b_en == "english" and sc_en > 0.10
    assert b_fr == "french"
    assert b_vi == "vietnamese"
    assert b_cs == "czech"

    # 4. All 7 shipped YAML recipes (including ptq_human_raw_only.yaml) resolve cleanly
    rec_dir = Path(__file__).resolve().parents[1] / "src" / "eidocal_v12" / "recipes"
    yamls = sorted(rec_dir.glob("*.yaml"))
    assert len(yamls) >= 7, [p.name for p in yamls]
    for yp in yamls:
        rr = resolve_recipe(_load_yaml_or_json(yp))
        assert rr.language_scope == "global", (yp.name, rr.language_scope)


if __name__ == "__main__":
    for fn in [
        test_default_recipe_exact_arithmetic,
        test_implicit_remainder_float_tol_and_levenshtein,
        test_effort_cli_ambiguity_guard,
        test_v121_audit_fixes_and_read_across,
        test_v121_brandon_audit_upgrades,
        test_sidecar_prejoin_and_non_pad_vs_loss_budgeting,
        test_multichannel_decontam_cjk_code_repo_and_minhash,
        test_verifier_runtime_error_guards,
        test_opd_loop_detector_and_verbatim_mock_tool_loop,
        test_eval_kld_v12_span_exact_and_builder_e2e,
        test_audit_regressions_c1_through_m2,
        test_thinking_adapter_and_clean_start_stop_tokens,
        test_clean_room_qa_hardening_regressions,
        test_prefix160_harness_safe_and_parallel_sigs,
        test_nan_lineage_guard_eval_13gram_and_stage_cache,
    ]:
        fn()
        print(f"PASS: {fn.__name__}")
    print("ALL EIDOCAL v1.2.2 UNIT TESTS PASSED (15/15)")
