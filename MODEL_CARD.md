# Model Card — Unrealistic-Alpha 450M

## Overview

**Unrealistic-Alpha 450M** is an open-science, **449,106,944-parameter** dense decoder language model designed for **commercial `Apache-2.0` deployment** and trained from scratch on audited **`Public Domain`, `CC0`, `MIT`, `Apache-2.0`, `BSD`, `Unlicense`, `CC-BY`, `ODC-BY`, and NASA Public Use** sources using **Kaggle TPU v5e-8** (`bfloat16`).

See [ATTRIBUTION.md](ATTRIBUTION.md) for full Tier 1 vs. Tier 2 source credits. Raw training shards (`DoctorJhatka/unrealistic-alpha-60b`) are kept **private** for training infrastructure runs so third-party `CC-BY` raw texts are not redistributed publicly.

## Architecture

- **Type:** Llama-style dense causal decoder (`tie_word_embeddings=True`)
- **Parameters:** `449,106,944` (`50.33M` embeddings + `398.78M` transformer blocks)
- **Dimensions:** `26` layers, `hidden_dim=1024`, `intermediate_dim=3968` (SwiGLU), `num_heads=8`, `num_kv_heads=4` (`head_dim=128`, 2:1 GQA), `seq_len=2048`, `vocab_size=49152`
- **Tokenizer:** Custom Byte-Level BPE (`49,152` tokens) with individual `0–9` digit splitting (`Digits(individual_digits=True)`), ChatML (`<|im_start|>`, `<|im_end|>`), `<think>`/`</think>`, `<tool_call>`/`</tool_call>`, `<tool_response>`/`</tool_response>`, and `<|fim_*|>` atomic special tokens.

## Training & Audited Provenance Pipeline

- **Stage 0 (1.00B MVP Pilot — Completed):** `1,908` steps (`524,288` tokens/step) on Kaggle TPU v5e-8 (`eval/loss = 2.15`, `ARC-Easy 38.0%`, `HellaSwag 38.0%`, `LAMBADA 21.0%` at 1B tokens).
- **Stage 1 (90B Pretraining, 30 Audited Sources):** `MuonH` (`lr=0.025`, `adam_lr=6.0e-4`) across Math (`16%`: `proof-pile-2` `algebraic-stack`, `OpenStax` EN Math, first-party `SymPy`/`SciPy` derivations), Science & Engineering + Capped Bio (`31%`: `arXiv` non-SA, `USPTO`, `peS2o` STEM+Bio-capped, `LibreTexts`, `OpenStax` Science/Bio, `NASA NTRS`, `PressBooks`, `OERCommons`, Mixtral `Cosmopedia` OpenStax/Stanford), Code & Web Dev (`25%`: `stackv2_edu`, `stackv2` broad permissive incl. Assembly/CSS/TSX/Swift/C#/Java/C++/Rust/C, `stackv2_html`, `github_archive`, `PEPs`), History (`14%`: `PleIAs/US-PD-Newspapers`, `Library of Congress`, `Pre-1929 Books`, `DOAB`, `OpenStax` History/Social, `USGPO`, `Caselaw`), and Social/Everyday/Instructions (`14%`: non-SA `Data Provenance Initiative`, `Project Gutenberg`, `Ubuntu IRC`, `Regulations.gov`, `PleIAs/SEC`).
- **Stage 2 (10B Annealing — 100B Total, Ablation-Gated):** Linear LR decay on highest-signal Math (`28%` + arXiv), STEM (`31%`), Code & Web Dev (`22%`), and History/Instructions (`19%`), promoted only if Stage 2 outperforms Stage 1-only across val loss and capabilities.
- **Stage 3 (Commercial SFT + DPO):** Audited `OpenAssistant/oasst1` + `oasst2` (strict non-synthetic English ancestor-chain vetting), non-SA `DPI`, `openai/gsm8k` (`MIT`), `OpenStax` RAG/JSON grounding, and first-party `SymPy` `<tool_call>` + negative direct-answer calibration.
- **Provenance Ledger:** Emits extended per-document `data_manifest.jsonl` (`doc_id`, `upstream_source_id`, `raw_license_evidence`, `provenance_tier`, `filter_decision`, `transform_stage`), `DATA_PROVENANCE.md`, `ATTRIBUTION.md`, and `release_checksums.txt` audited via `ua-audit`.

## Evaluation Results *(Populated Post-Training)*

| Checkpoint | Stage1 vs Stage2 Delta | Math (No Tools / With Tools) | Instruction & Tool Over-trigger | History / RAG Abstention |
|---|---:|---:|---:|---:|
| `mvp-1b` | — | TBD | TBD | TBD |
| `base` (Stage 1 / Stage 2 Souped) | TBD | TBD | TBD | TBD |
| `main` (SFT + DPO) | TBD | TBD | TBD | TBD |

## Limitations & Responsible Use

- At 449.1M parameters, parameter capacity (~222 tokens/param at 100B) prioritizes core STEM/Math derivations, foundational Biology, History, and Social/Everyday reasoning; complex arithmetic/symbolic math is best paired with the sandboxed Python/`SymPy` execution layer (`ua-infer`), and factual RAG workflows use `"Not found in context"` abstention.
- v1 targets English and source code only; multilingual output outside English is filtered out of training.
- Zero `CC-BY-SA`, `NC`, scraped competitive programming/AoPS contest forums, ChatGPT (`UltraChat`), Llama-judged (`OpenR1-Math`), or research-restricted (`Dolci`) datasets are used.
