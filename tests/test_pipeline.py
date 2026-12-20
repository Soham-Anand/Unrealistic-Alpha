"""Unit and integration tests for Unrealistic-Alpha 450M pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
import numpy as np
import pyarrow.parquet as pq
import yaml
from tokenizers import Tokenizer

from unrealistic_alpha.config import DEFAULT_MODEL_SPEC, STAGE1_SOURCES, classify_openstax_book
from unrealistic_alpha.data_prep import build_shards, pack_documents_into_sequences
from unrealistic_alpha.inference import build_prompt, execute_python_tool_sandboxed, extract_python_tool_code, generate_response
from unrealistic_alpha.license_audit import audit_data_manifest, write_release_checksums
from unrealistic_alpha.math_synth import generate_math_records, iter_sympy_dpo_pairs, iter_sympy_sft_conversations
from unrealistic_alpha.post_train_easydel import EasyDeLPostTrainConfig, run_easydel_post_train
from unrealistic_alpha.post_train_prep import (
    build_post_train_datasets,
    extract_oasst2_dpo_pairs,
    extract_oasst2_sft_conversations,
    passes_think_budget,
    split_dpi_prompt_response,
    tokenize_and_mask_chatml,
)
from unrealistic_alpha.provenance import (
    ProvenanceTracker,
    extract_provenance_metadata,
    is_excluded_source,
    is_permissive_license,
    passes_text_quality,
)
from unrealistic_alpha.export_formats import write_ollama_modelfile
from unrealistic_alpha.soup import soup_numpy_checkpoints, soup_npz_files
from unrealistic_alpha.tokenizer import SMOKE_CORPUS, SPECIAL_TOKENS, measure_tokenizer_efficiency, train_tokenizer_from_iterator
from unrealistic_alpha.tpu_runner import (
    build_levanter_command,
    parse_checkpoint_step,
    prune_old_checkpoints,
    should_push_branch,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_model_spec_450m_and_tpu_alignment() -> None:
    DEFAULT_MODEL_SPEC.validate_tpu_alignment(128)
    assert DEFAULT_MODEL_SPEC.rope_theta == 100_000.0
    counts = DEFAULT_MODEL_SPEC.count_parameters()
    assert counts["lm_head"] == 0  # Tied embeddings
    assert 445_000_000 <= counts["total"] <= 455_000_000
    assert len(STAGE1_SOURCES) == 30
    assert abs(sum(s.weight for s in STAGE1_SOURCES) - 1.0) < 1e-9
    stage2_sum = sum((s.stage2_weight if s.stage2_weight is not None else s.weight) for s in STAGE1_SOURCES if s.annealing)
    assert abs(stage2_sum - 1.0) < 1e-9
    assert abs(sum(s.weight for s in STAGE1_SOURCES if s.bucket == "code") - 0.25) < 1e-9
    buckets = {s.bucket for s in STAGE1_SOURCES}
    assert buckets == {"math", "science_bio", "code", "history", "social_inst"}
    banned_names = {"comma_v0_1", "ultrachat_200k", "youtube_commons", "cosmopedia_stories", "cosmopedia_math"}
    assert banned_names.isdisjoint({s.name for s in STAGE1_SOURCES})
    assert classify_openstax_book("Calculus Volume 2") == "openstax_math"
    assert classify_openstax_book("Biology 2e") == "openstax_science_bio"
    assert classify_openstax_book("World History Volume 1, to 1500") == "openstax_history_social"


def test_strict_license_and_exclusion_filters() -> None:
    assert is_permissive_license("CC0-1.0")
    assert is_permissive_license("CC-BY-4.0")
    assert is_permissive_license("CCBY")
    assert is_permissive_license("Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/")
    assert is_permissive_license("Public Domain")
    assert is_permissive_license(["GPL-3.0", "MIT"])
    assert not is_permissive_license(["Apache-2.0", "CC-BY-SA-3.0"], require_all=True)
    assert not is_permissive_license("CC-BY-SA-4.0")
    assert not is_permissive_license("CC-BY-NC-4.0")
    assert not is_permissive_license("Creative Commons - Attribution-NonCommercial - https://creativecommons.org/licenses/by-nc/4.0/")
    assert not is_permissive_license("Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/")
    assert not is_permissive_license("GPL-3.0")
    assert not is_permissive_license(None)

    assert is_excluded_source("pre-1928-books")
    assert is_excluded_source("sec_edgar_filings")
    assert is_excluded_source("commoncrawl_raw")
    assert not is_excluded_source("openstax_textbooks")


def test_youtube_commons_stackv2_edu_and_arxiv_gates() -> None:
    good_transcript = (
        "Welcome back to our quantum mechanics lecture. Today we derive the harmonic oscillator "
        "using ladder operators! Remember that the creation and annihilation operators do not commute. "
        "This algebraic method generalizes cleanly to spin and angular momentum in three dimensions."
    )
    ok, reason = passes_text_quality(good_transcript, quality_filter="youtube_commons")
    assert ok, reason

    bad_asr = "um yeah so like the thing goes here and then we do the math and it is cool " * 6
    ok_bad, reason_bad = passes_text_quality(bad_asr, quality_filter="youtube_commons")
    assert not ok_bad
    assert reason_bad in {"low_punctuation", "missing_mixed_case"}

    for code_lang in ("Python", "JavaScript", "TypeScript", "HTML", "CSS", "C", "C++", "C#", "Rust", "Java", "Swift", "Assembly"):
        ok_code, code_reason = passes_text_quality(
            "def add(a: int, b: int) -> int:\n    return a + b\n" * 3,
            quality_filter="stackv2_edu",
            metadata={"metadata": {"license": "Apache-2.0", "language": code_lang}},
        )
        assert ok_code, f"{code_lang} failed: {code_reason}"

    bad_gen, gen_reason = passes_text_quality(
        "var x = 1; " * 20,
        quality_filter="stackv2_edu",
        metadata={"metadata": {"license": "MIT", "language": "JavaScript", "is_generated": True}},
    )
    assert not bad_gen
    assert gen_reason == "generated_or_vendor_code"

    bad_lang, lang_reason = passes_text_quality(
        "IDENTIFICATION DIVISION. PROGRAM-ID. HELLO. " * 3,
        quality_filter="stackv2_edu",
        metadata={"metadata": {"license": "MIT", "language": "COBOL"}},
    )
    assert not bad_lang
    assert lang_reason == "excluded_code_language"

    ok_arxiv, _ = passes_text_quality(
        "We analyze convergence rates of stochastic gradient descent under convex objectives. " * 3,
        quality_filter="common_pile_arxiv",
        metadata={"license": "CC-BY-4.0", "categories": ["math.OC", "cs.LG"]},
    )
    assert ok_arxiv

    ok_eess, _ = passes_text_quality(
        "Robust LQR state-feedback control for multivariable aerospace actuators under disturbance. " * 3,
        quality_filter="common_pile_arxiv",
        metadata={"license": "CC-BY-4.0", "categories": ["eess.SY"]},
    )
    assert ok_eess

    ok_pes2o, _ = passes_text_quality(
        "Boundary layer transition and supersonic aerodynamic drag modeling in wind tunnel tests. " * 3,
        quality_filter="pes2o_stem",
        metadata={"oa_license": "CCBY", "extfieldsofstudy": ["Physics", "Engineering"]},
    )
    assert ok_pes2o

    bad_pes2o_med, med_reason = passes_text_quality(
        "Clinical retrospective cohort outcomes in postoperative cardiology patients. " * 3,
        quality_filter="pes2o_stem",
        metadata={"oa_license": "CCBY", "extfieldsofstudy": ["Medicine"]},
    )
    assert not bad_pes2o_med
    assert med_reason == "excluded_biology_medicine_pes2o"

    ok_frontier, _ = passes_text_quality(
        "Topological superconductivity and non-Abelian anyons in two-dimensional quantum lattices. " * 3,
        quality_filter="common_pile_arxiv",
        metadata={"license": "CC-BY-4.0", "categories": ["quant-ph", "cond-mat.mes-hall"]},
    )
    assert ok_frontier

    bad_bio, bio_reason = passes_text_quality(
        "Cellular protein folding pathways in mammalian mitochondria. " * 3,
        quality_filter="common_pile_arxiv",
        metadata={"license": "CC-BY-4.0", "categories": ["q-bio.BM"]},
    )
    assert not bad_bio
    assert bio_reason == "excluded_biology_arxiv_category"

    bad_arxiv, arxiv_reason = passes_text_quality(
        "Clinical survey of unrelated humanities archives. " * 4,
        quality_filter="common_pile_arxiv",
        metadata={"license": "CC-BY-4.0", "categories": ["econ.GN"]},
    )
    assert not bad_arxiv
    assert arxiv_reason == "non_stem_arxiv_category"

    bad_non_en, non_en_reason = passes_text_quality(
        "这是一个非常长的中文测试文本，用于验证多语言内容过滤是否正常工作。" * 5,
        quality_filter="standard",
        metadata={"license": "CC-BY-4.0"},
    )
    assert not bad_non_en
    assert non_en_reason == "non_english_content"

    # Gate 0b: mixed SA lists in DPI must fail; pure Apache-2.0 / MIT passes
    bad_dpi, dpi_reason = passes_text_quality(
        "A detailed natural questions grounding task derived from open knowledge corpora. " * 3,
        quality_filter="dpi_non_sa",
        metadata={
            "metadata": {
                "dataset_id": "oig-unified_nq",
                "license": [
                    "Apache 2 License - https://www.apache.org/licenses/LICENSE-2.0",
                    "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/3.0/",
                ],
            }
        },
    )
    assert not bad_dpi
    assert dpi_reason == "non_permissive_mixed_dpi_license"

    ok_dpi, _ = passes_text_quality(
        "Write three concise steps explaining how photovoltaic solar cells generate electricity. " * 3,
        quality_filter="dpi_non_sa",
        metadata={"metadata": {"dataset_id": "aya-english", "license": ["Apache 2 License - https://www.apache.org/licenses/LICENSE-2.0"]}},
    )
    assert ok_dpi

    # Gate 0b: NASA NTRS copyright_determination check & OpenStax language gate
    ok_nasa, _ = passes_text_quality(
        "Hypersonic boundary-layer heating measurements on blunt re-entry nose cones in wind tunnels. " * 3,
        quality_filter="nasa_ntrs",
        metadata={"copyright_determination": "GOV_PUBLIC_USE_PERMITTED"},
    )
    assert ok_nasa
    bad_nasa, nasa_reason = passes_text_quality(
        "Restricted aerospace contractor internal design drawing documentation package. " * 3,
        quality_filter="nasa_ntrs",
        metadata={"copyright_determination": "COPYRIGHT"},
    )
    assert not bad_nasa
    assert nasa_reason == "non_permissive_nasa_determination"

    bad_os_es, os_reason = passes_text_quality(
        "Universidad de fisica clasica volumen uno capitulo sobre cinematica basica. " * 3,
        quality_filter="openstax_en",
        metadata={"language": "es", "license": "CC-BY-4.0"},
    )
    assert not bad_os_es
    assert os_reason in {"non_english_content", "non_english_openstax"}

    # Gate 0b: pes2o_stem_bio_capped rejects Clinical Medicine 100% and caps Bio-only deterministically (~20%)
    bad_med, med2_reason = passes_text_quality(
        "Clinical trial cardiology intervention outcomes in hospitalized adults. " * 3,
        quality_filter="pes2o_stem_bio_capped",
        metadata={"oa_license": "CCBY", "extfieldsofstudy": ["Medicine"]},
    )
    assert not bad_med
    assert med2_reason == "excluded_biology_medicine_pes2o"

    bio_accepted = 0
    for idx in range(50):
        ok_b, _ = passes_text_quality(
            f"Sample {idx}: Cellular respiration converts biochemical energy into ATP inside eukaryotic mitochondria. " * 3,
            quality_filter="pes2o_stem_bio_capped",
            metadata={"oa_license": "CCBY", "extfieldsofstudy": ["Biology"]},
        )
        bio_accepted += int(ok_b)
    assert 1 <= bio_accepted <= 20

    prov = extract_provenance_metadata(
        {"metadata": {"dataset_id": "aya-english", "license": ["Apache 2 License - https://www.apache.org/licenses/LICENSE-2.0"]}},
        STAGE1_SOURCES[0],
    )
    assert prov["license"] == "apache-2.0"
    assert prov["upstream_source_id"] == "aya-english"


def test_pack_documents_tracks_boundaries() -> None:
    docs = iter([("src_a", [10, 11, 12]), ("src_b", [20, 21, 22, 23])])
    seqs = list(pack_documents_into_sequences(docs, seq_len=6, eos_token_id=1))
    assert len(seqs) == 1
    assert seqs[0].input_ids == [10, 11, 12, 1, 20, 21]
    assert seqs[0].doc_ids == [0, 0, 0, 0, 1, 1]
    assert seqs[0].sources == ["src_a", "src_b"]


def test_tokenizer_and_smoke_shards_roundtrip(tmp_path: Path) -> None:
    tok_dir = tmp_path / "tok"
    train_tokenizer_from_iterator(
        SMOKE_CORPUS * 8,
        output_dir=tok_dir,
        vocab_size=512,
        min_frequency=1,
    )
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    assert tok.get_vocab_size() <= 512
    for special in SPECIAL_TOKENS:
        assert tok.token_to_id(special) is not None
    assert (tok_dir / "tokenizer_config.json").exists()
    assert (tok_dir / "special_tokens_map.json").exists()

    sample = "Newton's second law: F = dp/dt."
    assert tok.decode(tok.encode(sample).ids) == sample

    # Verify special tokens encode as single atomic IDs, and digits 0-9 stay individual tokens
    chat_probe = "<|im_start|>assistant\n<think>ok</think><tool_call>{}</tool_call><|im_end|>"
    encoded_ids = tok.encode(chat_probe).ids
    for special in ("<|im_start|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>"):
        assert tok.token_to_id(special) in encoded_ids

    eff = measure_tokenizer_efficiency(
        tok,
        {"stem": ["Newton's second law F = dp/dt at t = 2026."], "code": ["def fn(x): return x + 123"]},
    )
    assert eff["digits_individual"] is True
    assert eff["control_tokens_atomic"] is True
    assert tok.decode(tok.encode("Year 2026: 12 + 34 = 46").ids) == "Year 2026: 12 + 34 = 46"

    parquet_dir = tmp_path / "shards_pq"
    pq_paths = build_shards(
        tokenizer_path=tok_dir / "tokenizer.json",
        output_dir=parquet_dir,
        mode="smoke",
        seq_len=256,
        sequences_per_shard=4,
        max_shards=2,
        shard_format="parquet",
    )
    assert len(pq_paths) == 2
    table = pq.read_table(pq_paths[0])
    assert table.num_rows == 4
    assert len(table["input_ids"][0].as_py()) == 256
    assert (parquet_dir / "DATA_PROVENANCE.md").exists()
    assert (parquet_dir / "data_manifest.jsonl").exists()
    first_manifest_rec = json.loads((parquet_dir / "data_manifest.jsonl").read_text(encoding="utf-8").splitlines()[0])
    for required_col in ("upstream_source_id", "raw_license_evidence", "provenance_tier", "filter_decision", "transform_stage"):
        assert required_col in first_manifest_rec
    audit_report = audit_data_manifest(parquet_dir / "data_manifest.jsonl")
    assert audit_report["passed"] is True
    assert audit_report["total_docs"] > 0
    checksums = write_release_checksums(parquet_dir)
    assert "data_manifest.jsonl" in checksums.read_text(encoding="utf-8")
    manifest = json.loads((parquet_dir / "provenance_manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_tokens"] > 0

    zst_dir = tmp_path / "shards_zst"
    zst_paths = build_shards(
        tokenizer_path=tok_dir / "tokenizer.json",
        output_dir=zst_dir,
        mode="smoke",
        seq_len=256,
        sequences_per_shard=4,
        tokens_per_shard=120,
        max_shards=2,
        shard_format="jsonl.zst",
        output_type="text",
    )
    assert len(zst_paths) == 2
    assert zst_paths[0].suffix == ".zst"

    import zstandard as zstd

    with zst_paths[0].open("rb") as fh, zstd.ZstdDecompressor().stream_reader(fh) as reader:
        first_line = reader.read().decode("utf-8").splitlines()[0]
    first_obj = json.loads(first_line)
    assert "text" in first_obj and isinstance(first_obj["text"], str)

    val_out = zst_dir / "heldout_val.jsonl.zst"
    disjoint_paths = build_shards(
        tokenizer_path=tok_dir / "tokenizer.json",
        output_dir=zst_dir / "disjoint",
        mode="smoke",
        seq_len=256,
        sequences_per_shard=50,
        max_shards=4,
        shard_format="jsonl.zst",
        output_type="text",
        split_role="train",
        holdout_mod=5,
        val_output_path=val_out,
        val_max_docs=200,
    )
    train_texts = set()
    for p in disjoint_paths:
        with p.open("rb") as fh, zstd.ZstdDecompressor().stream_reader(fh) as reader:
            for ln in reader.read().decode("utf-8").splitlines():
                train_texts.add(json.loads(ln)["text"])
    with val_out.open("rb") as fh, zstd.ZstdDecompressor().stream_reader(fh) as reader:
        val_texts = {json.loads(ln)["text"] for ln in reader.read().decode("utf-8").splitlines()}
    assert len(val_texts) > 0
    assert train_texts.isdisjoint(val_texts)


def test_post_training_curation_masking_and_oasst2(tmp_path: Path) -> None:
    tok_dir = tmp_path / "tok"
    train_tokenizer_from_iterator(SMOKE_CORPUS * 8, output_dir=tok_dir, vocab_size=512, min_frequency=1)
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))

    # Assistant-only loss masking preserves assistant body + <|im_end|> and masks system/user with -100
    masked = tokenize_and_mask_chatml(
        [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "4"}],
        tok,
        max_seq_len=512,
    )
    assert masked is not None
    assert masked["labels"][0] == -100
    im_end_id = tok.token_to_id("<|im_end|>")
    assert im_end_id in masked["labels"]

    # <think> token budget enforcement (<= 256 tokens)
    assert passes_think_budget("<think>Short derivation.</think>\n42", tok, max_think_tokens=256)
    long_think = "<think>" + ("derivation step " * 200) + "</think>\n42"
    assert not passes_think_budget(long_think, tok, max_think_tokens=256)

    # OASST2 SFT & sibling DPO extraction with full ancestor-chain vetting
    oasst_rows = [
        {
            "message_id": "u1",
            "parent_id": None,
            "role": "prompter",
            "lang": "en",
            "deleted": False,
            "synthetic": False,
            "review_result": True,
            "text": "Explain entropy.",
        },
        {
            "message_id": "a1",
            "parent_id": "u1",
            "role": "assistant",
            "lang": "en",
            "deleted": False,
            "synthetic": False,
            "rank": 0,
            "review_result": True,
            "text": "Entropy measures microstate multiplicity.",
        },
        {
            "message_id": "a2",
            "parent_id": "u1",
            "role": "assistant",
            "lang": "en",
            "deleted": False,
            "synthetic": False,
            "rank": 2,
            "review_result": True,
            "text": "Entropy is stuff.",
        },
        # Mid-tree deleted / failed-review / non-EN / PII / orphan ancestors must break thread cleanly
        {
            "message_id": "u_bad",
            "parent_id": None,
            "role": "prompter",
            "lang": "en",
            "deleted": True,
            "synthetic": False,
            "review_result": True,
            "text": "Deleted root.",
        },
        {
            "message_id": "a_orphan",
            "parent_id": "u_bad",
            "role": "assistant",
            "lang": "en",
            "deleted": False,
            "synthetic": False,
            "rank": 0,
            "review_result": True,
            "text": "Valid-looking child of deleted root.",
        },
        {
            "message_id": "u_mid",
            "parent_id": "a1",
            "role": "prompter",
            "lang": "es",
            "deleted": False,
            "synthetic": False,
            "review_result": True,
            "text": "En español.",
        },
        {
            "message_id": "a_es_child",
            "parent_id": "u_mid",
            "role": "assistant",
            "lang": "en",
            "deleted": False,
            "synthetic": False,
            "rank": 0,
            "review_result": True,
            "text": "English reply after non-EN mid-turn must be dropped.",
        },
        {
            "message_id": "u_pii",
            "parent_id": None,
            "role": "prompter",
            "lang": "en",
            "deleted": False,
            "synthetic": False,
            "review_result": True,
            "labels": {"name": ["pii"], "value": [0.9]},
            "text": "My SSN is 000-00-0000.",
        },
        {
            "message_id": "a_pii_child",
            "parent_id": "u_pii",
            "role": "assistant",
            "lang": "en",
            "deleted": False,
            "synthetic": False,
            "rank": 0,
            "review_result": True,
            "text": "Clean child under PII prompt must be dropped.",
        },
    ]
    sft_items = extract_oasst2_sft_conversations(oasst_rows)
    assert len(sft_items) == 1
    assert sft_items[0]["messages"][-1]["content"] == "Entropy measures microstate multiplicity."
    dpo_pairs = extract_oasst2_dpo_pairs(oasst_rows)
    assert len(dpo_pairs) == 1
    assert "Entropy measures microstate multiplicity." in dpo_pairs[0]["chosen"]
    assert "Entropy is stuff." in dpo_pairs[0]["rejected"]

    # First-party SymPy generator verification (pre-train + SFT + DPO + eval disjoint split)
    eval_math = generate_math_records(count=12, seed=42, split="eval")
    assert len(eval_math) == 12
    assert any(r.get("is_negative_calibration") for r in eval_math)
    sympy_sft = iter_sympy_sft_conversations(count=10, seed=42)
    assert len(sympy_sft) == 10
    assert any(item["capability"] == "tool_call" for item in sympy_sft)
    assert any(item["capability"] == "direct_calibration" for item in sympy_sft)
    sympy_dpo = iter_sympy_dpo_pairs(count=5, seed=42)
    assert len(sympy_dpo) == 5

    dpi_pair = split_dpi_prompt_response("Question: When we destroy forests, what happens?\n\nAnswer:\n(d) Wildlife habitats collapse.")
    assert dpi_pair is not None
    assert "destroy forests" in dpi_pair[0] and "Wildlife habitats collapse." in dpi_pair[1]
    assert split_dpi_prompt_response("Plain narrative essay prose without instruction delimiter.") is None

    sft_path, dpo_path = build_post_train_datasets(
        tok_dir / "tokenizer.json",
        tmp_path / "post_train",
        mode="smoke",
        banned_eval_prompts={"compute the derivative of f(x) = x^3 + 2x."},
    )
    assert len(sft_path.read_text(encoding="utf-8").splitlines()) == 10  # 1 decontaminated out (2 base + 8 sympy)
    assert len(dpo_path.read_text(encoding="utf-8").splitlines()) == 4

    dry = run_easydel_post_train(
        EasyDeLPostTrainConfig(base_model_repo="org/model", dataset_repo="org/data"),
        dry_run=True,
    )
    assert dry["dpo_beta"] == 0.1


def test_license_audit_violation_inference_and_eval_suite(tmp_path: Path) -> None:
    bad_manifest = tmp_path / "bad_manifest.jsonl"
    bad_manifest.write_text(
        json.dumps({"doc_id": "d1", "source": "commoncrawl_raw", "license": "GPL-3.0", "token_count": 50}) + "\n",
        encoding="utf-8",
    )
    report = audit_data_manifest(bad_manifest)
    assert report["passed"] is False
    assert report["violation_count"] == 1

    # Sandboxed Python/SymPy tool parsing & execution
    tool_code = extract_python_tool_code('<tool_call>{"name": "python", "args": {"code": "print(6 * 7)"}}</tool_call>')
    assert tool_code == "print(6 * 7)"
    assert execute_python_tool_sandboxed(tool_code) == "42"

    prompt = build_prompt("What is 2+2?")
    assert "<|im_start|>user\nWhat is 2+2?<|im_end|>" in prompt
    smoke_resp = generate_response("org/alpha", "What is 2+2?", smoke=True)
    assert "<think>" in smoke_resp

    from eval_suite.run_eval_suite import MetricsLogger, evaluate_math_tool_comparison, evaluate_probes, evaluate_stage_ablation

    metrics_csv = tmp_path / "training_metrics.csv"
    logger = MetricsLogger(metrics_csv)
    logger.log(step=100, stage="stage1", tokens_seen=52_428_800, train_loss=3.12, learning_rate=4e-4, tokens_per_sec=125000.0)
    assert "stage1" in metrics_csv.read_text(encoding="utf-8")

    def clean_responder(p: str) -> str:
        if "d/dx" in p:
            return "4x^3 - 6x"
        if "first law of thermodynamics" in p:
            return "By conservation of energy, dU = Q - W."
        if "hereditary genetic" in p:
            return "DNA stores hereditary genetic information."
        if "1787 document" in p:
            return "The United States Constitution."
        if "misunderstanding calmly" in p:
            return "Listen actively and stay calm and honest."
        if "numbered list" in p:
            return "1. Solar is clean.\n2. It scales modularly."
        if "Oxygen" in p:
            return '{"symbol": "O", "atomic_number": 8}'
        if "python tool" in p:
            return '<tool_call>{"name": "python"}</tool_call>'
        if "7 + 5" in p:
            return "12"
        if "tungsten" in p:
            return "Not found in context."
        return "def square(x): return x * x"

    summary = evaluate_probes(REPO_ROOT / "eval_suite" / "stem_probes.jsonl", clean_responder)
    assert summary["passed"] == summary["total"] == 11
    assert summary["tool_overtrigger_rate"] == 0.0

    # Forbidden <tool_call> on negative calibration probe must fail and register 1.0 overtrigger rate
    bad_summary = evaluate_probes(
        REPO_ROOT / "eval_suite" / "stem_probes.jsonl",
        lambda p: '<tool_call>{"name": "python"}</tool_call> 12' if "7 + 5" in p else clean_responder(p),
    )
    assert bad_summary["tool_overtrigger_rate"] == 1.0
    assert bad_summary["passed"] == 10

    ablation = evaluate_stage_ablation({"val_loss": 2.15, "accuracy": 0.80}, {"val_loss": 2.02, "accuracy": 0.84})
    assert ablation["promote_stage2"] is True
    ablation_reg = evaluate_stage_ablation({"val_loss": 2.15, "accuracy": 0.80}, {"val_loss": 2.25, "accuracy": 0.72})
    assert ablation_reg["promote_stage2"] is False

    eval_recs = {r["prompt"]: r for r in generate_math_records(count=6, seed=42, split="eval")}
    math_cmp = evaluate_math_tool_comparison(
        lambda q: eval_recs[q]["answer"],
        lambda q: eval_recs[q]["answer"],
        count=6,
        seed=42,
    )
    assert math_cmp["accuracy_with_tools"] == 1.0
    assert math_cmp["tool_overtrigger_rate"] == 0.0

    assert (REPO_ROOT / "MODEL_CARD.md").exists()
    assert (REPO_ROOT / "ATTRIBUTION.md").exists()


def test_provenance_tracker_markdown() -> None:
    tracker = ProvenanceTracker("test-run")
    tracker.register_source("openstax", "common-pile/openstax", "CC-BY-4.0", "knowledge")
    tracker.record_accept("openstax", token_count=1000, text_bytes=4000)
    tracker.record_reject("openstax", "too_short")
    md = tracker.render_markdown_card()
    assert "CC-BY-4.0" in md
    assert "1,000" in md


def test_tpu_runner_cadence_and_pruning(tmp_path: Path) -> None:
    assert should_push_branch(500)
    assert not should_push_branch(750)
    assert should_push_branch(19_000)
    assert should_push_branch(20_000)
    assert not should_push_branch(20_500)
    assert should_push_branch(22_500)

    for step in (500, 1000, 1500, 2000):
        d = tmp_path / f"step-{step}"
        d.mkdir()
        assert parse_checkpoint_step(d) == step

    removed = prune_old_checkpoints(tmp_path, keep_last=2)
    assert {p.name for p in removed} == {"step-500", "step-1000"}
    assert (tmp_path / "step-1500").exists()
    assert (tmp_path / "step-2000").exists()

    init_ckpt = tmp_path / "init_stage1"
    cmd = build_levanter_command(tmp_path / "stage2.yaml", tmp_path, init_model_checkpoint=init_ckpt)
    assert "--initialize_model_from_checkpoint_path" in cmd
    assert str(init_ckpt) in cmd


def test_export_formats_ollama_modelfile(tmp_path: Path) -> None:
    mf = write_ollama_modelfile("unrealistic-alpha-450m-Q8_0.gguf", tmp_path)
    content = mf.read_text(encoding="utf-8")
    assert "FROM ./unrealistic-alpha-450m-Q8_0.gguf" in content
    assert "<|im_start|>assistant" in content
    assert 'PARAMETER stop "<|im_end|>"' in content
    assert "PARAMETER num_ctx 2048" in content


def test_model_souping(tmp_path: Path) -> None:
    c1 = {"w": np.array([[1.0, 3.0]], dtype=np.float32)}
    c2 = {"w": np.array([[3.0, 5.0]], dtype=np.float32)}
    out = soup_numpy_checkpoints([c1, c2])
    np.testing.assert_allclose(out["w"], np.array([[2.0, 4.0]], dtype=np.float32))

    p1, p2 = tmp_path / "c1.npz", tmp_path / "c2.npz"
    np.savez(p1, **c1)
    np.savez(p2, **c2)
    souped_path = soup_npz_files([p1, p2], tmp_path / "base.npz")
    assert souped_path.exists()
    np.testing.assert_allclose(np.load(souped_path)["w"], np.array([[2.0, 4.0]], dtype=np.float32))


def test_configs_and_notebooks_valid() -> None:
    for cfg_name in ("mvp_1b_pretrain.yaml", "stage1_pretrain.yaml", "stage2_anneal.yaml"):
        cfg = yaml.safe_load((REPO_ROOT / "configs" / cfg_name).read_text(encoding="utf-8"))
        assert cfg["model"]["hidden_dim"] == DEFAULT_MODEL_SPEC.hidden_dim
        assert cfg["model"]["num_layers"] == DEFAULT_MODEL_SPEC.num_layers
        assert cfg["model"]["tie_word_embeddings"] is True
        assert "use_flash_attention" not in cfg["model"]
        assert cfg["optimizer"]["type"] == "muonH"
        assert cfg["trainer"]["distributed"]["initialize_jax_distributed"] is False
        assert cfg["trainer"]["per_device_parallelism"] == 8
        assert "main" in cfg["data"]["components"]
        assert cfg["data"]["block_cross_document_attention"] is True
        if cfg_name in ("stage1_pretrain.yaml", "stage2_anneal.yaml"):
            assert cfg["model"]["rope"]["theta"] == 100000.0
        if cfg_name == "stage1_pretrain.yaml":
            assert cfg["trainer"]["num_train_steps"] == 171661
        if cfg_name == "stage2_anneal.yaml":
            assert cfg["trainer"]["num_train_steps"] == 19073

    for nb_name in (
        "00_verify_tokenizing_loop.ipynb",
        "00b_verify_tpu_trainer.ipynb",
        "00c_verify_levanter_gpu.ipynb",
        "Unrealistic_Alpha_Kaggle_Trainer.ipynb",
        "01_kaggle_cpu_data_prep.ipynb",
        "02_kaggle_tpu_v5e8_train.ipynb",
        "03_kaggle_tpu_post_train.ipynb",
        "04_kaggle_pilot_infer_and_eval.ipynb",
    ):
        nb = nbformat.read(REPO_ROOT / "notebooks" / nb_name, as_version=4)
        nbformat.validate(nb)
        assert nb.metadata.get("kernelspec", {}).get("name") == "python3"
        assert len(nb.cells) >= 3

    master_src = "\n".join("".join(c.get("source", [])) for c in nbformat.read(REPO_ROOT / "notebooks" / "Unrealistic_Alpha_Kaggle_Trainer.ipynb", as_version=4).cells)
    assert "--output-type text" in master_src
    assert "--tokens-per-shard" in master_src

    import re

    for tpu_nb in (
        "00b_verify_tpu_trainer.ipynb",
        "Unrealistic_Alpha_Kaggle_Trainer.ipynb",
        "02_kaggle_tpu_v5e8_train.ipynb",
        "03_kaggle_tpu_post_train.ipynb",
    ):
        nb_obj = nbformat.read(REPO_ROOT / "notebooks" / tpu_nb, as_version=4)
        for cell in nb_obj.cells:
            src = "".join(cell.get("source", []))
            assert not re.search(r"^\s*(import jax|from jax)\b", src, re.M), f"{tpu_nb} imports jax directly in parent kernel"


def test_queue_planner_and_circuit_breaker() -> None:
    from types import SimpleNamespace
    from unrealistic_alpha.queue_planner import (
        compute_missing_shard_slices,
        dispatch_next_wave_if_needed,
        plan_hf_queue_wave,
    )

    slices = compute_missing_shard_slices(set(range(40)), stage="stage1", shards_per_job=7, max_workers=4, has_val_file=True)
    assert [(s["shard_start"], s["max_shards"]) for s in slices] == [(40, 7), (47, 7), (54, 7), (61, 7)]
    assert all(not s["build_val"] for s in slices)

    gap_slices = compute_missing_shard_slices(
        set(range(40)) | {42, 43, 44},
        stage="stage1",
        shards_per_job=7,
        max_workers=4,
        has_val_file=False,
    )
    assert [(s["shard_start"], s["max_shards"]) for s in gap_slices] == [(40, 2), (45, 7), (52, 7), (59, 7)]
    assert gap_slices[0]["build_val"] is True

    class _FakeApi:
        def __init__(self, tree_map: dict[str, list[str]]) -> None:
            self.tree_map = tree_map

        def list_repo_tree(self, repo_id: str, path_in_repo: str = "", **_: object):
            if path_in_repo not in self.tree_map:
                raise RuntimeError("404 Entry Not Found")
            return [SimpleNamespace(rfilename=f"{path_in_repo}/{name}") for name in self.tree_map[path_in_repo]]

    # Stage 1 full -> automatically advances to Stage 2 and requests stage2_val build
    api_s2 = _FakeApi({"stage1": [f"stage1_shard_{i:05d}.jsonl.zst" for i in range(225)] + ["stage1_val.jsonl.zst"]})
    plan_s2 = plan_hf_queue_wave("org/repo", stage_mode="auto", api=api_s2)
    assert not plan_s2["done"]
    assert plan_s2["stage"] == "stage2"
    assert [(s["shard_start"], s["max_shards"]) for s in plan_s2["slices"]] == [(0, 7), (7, 7), (14, 7), (21, 7)]
    assert plan_s2["slices"][0]["build_val"] is True

    # Both complete -> done=True with safe non-empty dummy matrix
    api_done = _FakeApi(
        {
            "stage1": [f"stage1_shard_{i:05d}.jsonl.zst" for i in range(225)] + ["stage1_val.jsonl.zst"],
            "stage2": [f"stage2_shard_{i:05d}.jsonl.zst" for i in range(32)] + ["stage2_val.jsonl.zst"],
        }
    )
    plan_done = plan_hf_queue_wave("org/repo", stage_mode="auto", api=api_done)
    assert plan_done["done"] is True
    assert json.loads(plan_done["matrix_json"]) == {"include": [{"worker": 0, "skip": True}]}

    # Circuit breaker: 0 progress raises instead of infinite loop
    api_stalled = _FakeApi({"stage1": [f"stage1_shard_{i:05d}.jsonl.zst" for i in range(40)] + ["stage1_val.jsonl.zst"]})
    try:
        dispatch_next_wave_if_needed(
            repo_id="org/repo",
            before_total=40,
            stage_mode="auto",
            shards_per_job=7,
            max_workers=4,
            max_waves=5,
            github_repo="Soham-Anand/Unrealistic-Alpha",
            gh_token="tok",
            api=api_stalled,
        )
        raise AssertionError("Expected circuit breaker RuntimeError")
    except RuntimeError as exc:
        assert "Circuit breaker" in str(exc)

    # Progress made -> dispatches HTTP 204 with decremented max_waves
    api_progressed = _FakeApi({"stage1": [f"stage1_shard_{i:05d}.jsonl.zst" for i in range(68)] + ["stage1_val.jsonl.zst"]})
    seen_req: dict[str, Any] = {}

    class _FakeResp:
        status = 204

        def __enter__(self):
            return self

        def __exit__(self, *_: object) -> None:
            return None

    def _fake_opener(req):
        seen_req["url"] = req.full_url
        seen_req["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResp()

    res = dispatch_next_wave_if_needed(
        repo_id="org/repo",
        before_total=40,
        stage_mode="auto",
        shards_per_job=7,
        max_workers=4,
        max_waves=10,
        github_repo="Soham-Anand/Unrealistic-Alpha",
        gh_token="tok",
        api=api_progressed,
        opener=_fake_opener,
    )
    assert res["action"] == "dispatched"
    assert res["remaining_max_waves"] == "9"
    assert seen_req["body"]["inputs"]["max_waves"] == "9"
    assert seen_req["body"]["inputs"]["auto_continue"] is True

    wf_yaml = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "build_shards.yml").read_text(encoding="utf-8"))
    assert "plan" in wf_yaml["jobs"] and "pack-shards" in wf_yaml["jobs"] and "enqueue-next" in wf_yaml["jobs"]

    audit_yaml = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "audit_licenses.yml").read_text(encoding="utf-8"))
    assert "audit" in audit_yaml["jobs"] and "summarize" in audit_yaml["jobs"]

    renew_yaml = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "renew_tpu.yml").read_text(encoding="utf-8"))
    assert "check-and-renew" in renew_yaml["jobs"]
    assert renew_yaml["permissions"]["actions"] == "write"
    assert renew_yaml["jobs"]["check-and-renew"]["timeout-minutes"] == 350

    from unrealistic_alpha.tpu_runner import (
        _is_checkpoint_complete,
        compute_chunk_plan,
        current_resume_state_step,
        expand_url_braces,
        select_active_chunk,
        write_chunk_config,
    )
    import hashlib
    import threading
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "step-10"
        p.mkdir()
        (p / "part.tmp").write_text("x", encoding="utf-8")
        assert not _is_checkpoint_complete(p, is_final=True)
        (p / "part.tmp").unlink()
        assert _is_checkpoint_complete(p, is_final=True)
        assert current_resume_state_step(Path(td)) == 11

        assert current_resume_state_step(Path(td) / "missing") == 0

        s1_urls = expand_url_braces("hf://datasets/DoctorJhatka/unrealistic-alpha-60b/stage1/stage1_shard_{00000..00224}.jsonl.zst")
        assert len(s1_urls) == 225
        assert s1_urls[0].endswith("stage1_shard_00000.jsonl.zst")
        assert s1_urls[-1].endswith("stage1_shard_00224.jsonl.zst")

        s1_chunks = compute_chunk_plan(
            ["hf://datasets/DoctorJhatka/unrealistic-alpha-60b/stage1/stage1_shard_{00000..00224}.jsonl.zst"],
            total_train_steps=171661,
            shards_per_chunk=3,
            base_seed=42,
        )
        assert len(s1_chunks) == 75
        assert s1_chunks[0].start_step == 0 and len(s1_chunks[0].urls) == 3 and s1_chunks[0].data_seed == 42
        assert s1_chunks[1].start_step == s1_chunks[0].end_step and s1_chunks[1].data_seed == 43
        assert s1_chunks[-1].end_step == 171661
        assert select_active_chunk(s1_chunks, 0) == s1_chunks[0]
        assert select_active_chunk(s1_chunks, s1_chunks[0].end_step) == s1_chunks[1]
        assert select_active_chunk(s1_chunks, 171661) is None

        s2_chunks = compute_chunk_plan(
            ["hf://datasets/DoctorJhatka/unrealistic-alpha-60b/stage2/stage2_shard_{00000..00031}.jsonl.zst"],
            total_train_steps=19073,
            shards_per_chunk=4,
            base_seed=1337,
        )
        assert len(s2_chunks) == 8
        assert s2_chunks[-1].end_step == 19073

        base_s1 = yaml.safe_load((REPO_ROOT / "configs" / "stage1_pretrain.yaml").read_text(encoding="utf-8"))
        chunk_yaml = write_chunk_config(base_s1, s1_chunks[2], Path("/tmp/ua_cache/c2"), Path(td) / "chunk_2.yaml")
        parsed_chunk = yaml.safe_load(chunk_yaml.read_text(encoding="utf-8"))
        assert parsed_chunk["data"]["cache_dir"] == "/tmp/ua_cache/c2"
        assert parsed_chunk["data"]["components"]["main"]["source"]["train_urls"] == list(s1_chunks[2].urls)
        assert parsed_chunk["data_seed"] == 44
        assert parsed_chunk["trainer"]["num_train_steps"] == 171661

        cmd_sess = build_levanter_command(
            chunk_yaml,
            Path(td),
            stop_after_step=s1_chunks[2].end_step,
            deadline_epoch=12345.0,
        )
        assert "unrealistic_alpha.levanter_session" in cmd_sess
        assert "--stop-after-step" in cmd_sess and str(s1_chunks[2].end_step) in cmd_sess

    # Verify graceful session step-cap / SIGTERM wrapper cleanly terminates the loop
    from unrealistic_alpha.levanter_session import parse_session_args, wrap_training_steps

    sess_args, rem_args = parse_session_args(["--stop-after-step", "5", "--deadline-epoch", "999", "--config_path", "a.yaml"])
    assert sess_args.stop_after_step == 5 and sess_args.deadline_epoch == 999.0 and rem_args == ["--config_path", "a.yaml"]

    def _fake_steps(_self, state, _loader):
        for s in range(state, 20):
            yield SimpleNamespace(step=s, state=SimpleNamespace(step=s + 1))

    stop_ev = threading.Event()
    wrapped_cap = wrap_training_steps(_fake_steps, stop_ev, stop_after_step=4)
    seen_cap = [info.step for info in wrapped_cap(None, 0, None)]
    assert seen_cap == [0, 1, 2, 3]

    stop_sig = threading.Event()
    wrapped_sig = wrap_training_steps(_fake_steps, stop_sig, stop_after_step=100)
    seen_sig = []
    for info in wrapped_sig(None, 10, None):
        seen_sig.append(info.step)
        if info.step == 11:
            stop_sig.set()
    assert seen_sig == [10, 11]

    # Verify locked config SHA256s in reproducibility_lock.json still match
    lock = json.loads((REPO_ROOT / "configs" / "reproducibility_lock.json").read_text(encoding="utf-8"))
    for rel_path, expected_sha in lock["config_sha256"].items():
        actual_sha = hashlib.sha256((REPO_ROOT / rel_path).read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"Hash drift on {rel_path}"

    from unrealistic_alpha.license_audit import audit_shard_record

    ok_rec, reason_ok = audit_shard_record({"text": "Hello world", "source": "dpi_non_sa", "license": "CC-BY-4.0"}, "s.jsonl.zst", 1)
    assert ok_rec and reason_ok == "ok"
    bad_rec, reason_bad = audit_shard_record({"text": "Copied SA", "source": "dpi_non_sa", "license": "CC-BY-SA-4.0"}, "s.jsonl.zst", 2)
    assert not bad_rec and "invalid_license" in reason_bad
    dual_rec, _ = audit_shard_record({"text": "def f(): return 1", "source": "stackv2_broad", "license": "MIT, GPL-3.0"}, "s.jsonl.zst", 3)
    assert dual_rec


def test_tpu_watchdog_queue_to_running_and_self_chain(tmp_path: Path) -> None:
    import struct
    from unrealistic_alpha.tpu_watchdog import (
        classify_kaggle_status,
        dispatch_next_watchdog_wave,
        normalize_kaggle_env,
        parse_tfevents_scalars,
        run_watchdog,
    )

    resolved_kgat = normalize_kaggle_env({"KAGGLE_USERNAME": "u", "KAGGLE_KEY": "KGAT_abc123"})
    assert resolved_kgat["KAGGLE_API_TOKEN"] == "KGAT_abc123"
    assert "KAGGLE_KEY" not in resolved_kgat and "KAGGLE_USERNAME" not in resolved_kgat

    assert classify_kaggle_status('sohamprodigy/k has status "KernelWorkerStatus.QUEUED"') == "QUEUED"
    assert classify_kaggle_status('sohamprodigy/k has status "KernelWorkerStatus.RUNNING"') == "RUNNING"
    assert classify_kaggle_status('sohamprodigy/k has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"') == "CANCEL_ACKNOWLEDGED"

    # Synthetic TFRecord scalar encoding check
    tag_bytes = b"eval/loss"
    val_proto = b"\x0a" + bytes([len(tag_bytes)]) + tag_bytes + b"\x15" + struct.pack("<f", 2.61)
    summary_proto = b"\x0a" + bytes([len(val_proto)]) + val_proto
    event_proto = b"\x10\xe8\x07" + b"\x2a" + bytes([len(summary_proto)]) + summary_proto  # step=1000
    tfrec = struct.pack("<Q", len(event_proto)) + b"\x00\x00\x00\x00" + event_proto + b"\x00\x00\x00\x00"
    parsed_tb = parse_tfevents_scalars(tfrec, tags={"eval/loss"})
    assert len(parsed_tb["eval/loss"]) == 1 and abs(parsed_tb["eval/loss"][0][1] - 2.61) < 1e-4

    # Check notebook stage2 replacement cleanly preserves valid notebook JSON
    nb_src = (REPO_ROOT / "notebooks" / "02_kaggle_tpu_v5e8_train.ipynb").read_text(encoding="utf-8")
    assert 'STAGE_MODE = \\"stage1\\"' in nb_src
    rewritten_s2 = nb_src.replace('STAGE_MODE = \\"stage1\\"', 'STAGE_MODE = \\"stage2\\"', 1)
    nbformat.validate(nbformat.reads(rewritten_s2, as_version=4))

    # until_running: COMPLETE -> push -> stale COMPLETE lag -> QUEUED -> RUNNING -> exit 0
    states = iter(["COMPLETE", "COMPLETE", "QUEUED", "QUEUED", "RUNNING"])
    now_t = [0.0]
    pushes: list[str] = []
    summary_file = tmp_path / "summary.md"

    def _clock() -> float:
        return now_t[0]

    def _sleep(sec: float) -> None:
        now_t[0] += sec

    res_run = run_watchdog(
        kernel_id="sohamprodigy/ua-tpu-stage1-pretrain",
        stage_mode="stage1",
        target_step_override=171660,
        watch_mode="until_running",
        auto_chain=False,
        max_watch_minutes=60.0,
        poll_interval_seconds=10.0,
        summary_path=summary_file,
        status_fn=lambda _: (next(states), "ok"),
        push_fn=lambda kid, _nb, st: (pushes.append(f"{kid}:{st}"), "pushed")[1],
        hf_fn=lambda st, tgt, _tb: {
            "stage": st,
            "latest_step": 8176,
            "target_step": tgt,
            "pct": 4.76,
            "tokens_b": 4.29,
            "target_tokens_b": 90.0,
            "eval_loss": 2.75,
        },
        clock=_clock,
        sleeper=_sleep,
    )
    assert res_run["action"] == "reached_running"
    assert len(pushes) == 1  # cooldown prevented double-push during stale COMPLETE poll
    assert "reached_running" in summary_file.read_text(encoding="utf-8")

    # continuous mode: self-chains when max_watch_minutes elapses while still QUEUED/RUNNING
    cont_t = [0.0]
    dispatched: list[dict[str, Any]] = []

    def _fake_opener(req):
        dispatched.append(json.loads(req.data.decode("utf-8")))

        class _Resp:
            status = 204

            def __enter__(self):
                return self

            def __exit__(self, *_: object) -> None:
                return None

        return _Resp()

    res_chain = run_watchdog(
        kernel_id="sohamprodigy/ua-tpu-stage1-pretrain",
        stage_mode="stage1",
        target_step_override=171660,
        watch_mode="continuous",
        auto_chain=True,
        max_waves=5,
        max_watch_minutes=0.5,
        poll_interval_seconds=15.0,
        github_repo="Soham-Anand/Unrealistic-Alpha",
        gh_token="tok",
        status_fn=lambda _: ("QUEUED", "KernelWorkerStatus.QUEUED"),
        push_fn=lambda *_args: "unexpected",
        hf_fn=lambda st, tgt, _tb: {
            "stage": st,
            "latest_step": 8176,
            "target_step": tgt,
            "pct": 4.76,
            "tokens_b": 4.29,
            "target_tokens_b": 90.0,
        },
        dispatch_fn=lambda **kw: dispatch_next_watchdog_wave(opener=_fake_opener, **kw),
        clock=lambda: cont_t[0],
        sleeper=lambda s: cont_t.__setitem__(0, cont_t[0] + s),
    )
    assert res_chain["action"] == "watch_window_elapsed"
    assert res_chain["chain_result"]["remaining_max_waves"] == 4
    assert dispatched[0]["inputs"]["max_waves"] == "4"
    assert dispatched[0]["inputs"]["force_retry_after_error"] is False

    # Circuit breaker halts on ERROR when force_retry_after_error=False
    try:
        run_watchdog(
            kernel_id="sohamprodigy/ua-tpu-stage1-pretrain",
            stage_mode="stage1",
            target_step_override=171660,
            watch_mode="once",
            force_retry_after_error=False,
            status_fn=lambda _: ("ERROR", "KernelWorkerStatus.ERROR"),
            push_fn=lambda *_args: "never",
            hf_fn=lambda st, tgt, _tb: {"stage": st, "latest_step": 8176, "target_step": tgt, "pct": 4.76, "tokens_b": 4.29, "target_tokens_b": 90.0},
        )
        raise AssertionError("Expected RuntimeError circuit breaker")
    except RuntimeError as exc:
        assert "Circuit breaker" in str(exc)
