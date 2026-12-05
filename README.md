# Unrealistic-Alpha (450M Open-Science LLM)

An end-to-end **449.1M-parameter dense decoder LLM** trained from scratch on **strictly CC0 / CC-BY / permissive code provenance** (**100B tokens**: 90B Stage 1 + 10B Stage 2), engineered for **Kaggle TPU v5e-8** execution with [Levanter](https://github.com/stanford-crfm/levanter).

## 1. Architecture (TPU-128 Aligned, 449.1M Params)

Every matrix dimension is a multiple of **128** for maximum TPU v5e MXU throughput (`bfloat16`):

| Parameter | Value | Notes |
|---|---:|---|
| `vocab_size` | `49,152` | `384 × 128`, custom CC0/CC-BY Byte-Level BPE |
| `seq_len` | `2,048` | `16 × 128`, packed with document-boundary IDs |
| `hidden_dim` | `1,024` | `8 × 128` |
| `intermediate_dim` | `3,968` | `31 × 128`, SwiGLU |
| `num_layers` | `26` | Pre-RMSNorm |
| `num_heads` / `num_kv_heads` | `8` / `4` | `head_dim = 128`, 2:1 GQA, RoPE (`theta=100,000`) |
| `tie_word_embeddings` | `true` | Exact total: **449,106,944** params |

## 2. Repository Layout

- [pyproject.toml](pyproject.toml) — Package definition (`sympy` included) & optional `[data]`, `[swh]`, `[tpu]`, `[eval]`, `[dev]` extras.
- [src/unrealistic_alpha/config.py](src/unrealistic_alpha/config.py) — Model spec, exact parameter counter, OpenStax ordered chapter extraction, and audited 30-source Stage 1/2 registry.
- [src/unrealistic_alpha/math_synth.py](src/unrealistic_alpha/math_synth.py) — First-party `Apache-2.0` `SymPy`/`SciPy` math derivations, `<tool_call>` trajectories, DPO pairs, and negative direct-answer calibration.
- [src/unrealistic_alpha/provenance.py](src/unrealistic_alpha/provenance.py) — Strict non-SA/non-NC license allowlist (`require_all`), Biology cap, NASA/OpenStax/DPI gates, extended provenance ledger, and `DATA_PROVENANCE.md` generator.
- [src/unrealistic_alpha/tokenizer.py](src/unrealistic_alpha/tokenizer.py) — Custom 49,152-vocab Byte-Level BPE trainer with single-digit (`0-9`) splitting and domain efficiency metrics (`ua-train-tokenizer`).
- [src/unrealistic_alpha/data_prep.py](src/unrealistic_alpha/data_prep.py) — Deterministic Kaggle CPU shard packer & HF Hub uploader (`ua-prep-shards`).
- [src/unrealistic_alpha/tpu_runner.py](src/unrealistic_alpha/tpu_runner.py) — 8h 30m graceful auto-resume TPU runner with background HF Hub branch uploads (`ua-tpu-run`).
- [src/unrealistic_alpha/soup.py](src/unrealistic_alpha/soup.py) — Week 4 checkpoint souping utility for `.npz` & HF `safetensors` (`ua-soup`).
- [src/unrealistic_alpha/export_formats.py](src/unrealistic_alpha/export_formats.py) — Multi-format release exporter (`bfloat16` safetensors, `GGUF` F16/Q8_0/Q4_K_M, Ollama `Modelfile`, optional MLX, `ua-export`).
- [src/unrealistic_alpha/post_train_prep.py](src/unrealistic_alpha/post_train_prep.py) — Commercial `Apache-2.0` ChatML SFT + DPO curation (`OASST1/2` ancestor-vetted, non-SA DPI, `GSM8K`, `OpenStax` RAG/JSON, `SymPy`, `ua-prep-post-train`).
- [src/unrealistic_alpha/post_train_easydel.py](src/unrealistic_alpha/post_train_easydel.py) — EasyDeL TPU v5e-8 SFT + DPO pipeline (`ua-post-train`).
- [src/unrealistic_alpha/license_audit.py](src/unrealistic_alpha/license_audit.py) — Per-document `data_manifest.jsonl` license audit & `release_checksums.txt` generator (`ua-audit`).
- [src/unrealistic_alpha/inference.py](src/unrealistic_alpha/inference.py) — Reproducible ChatML + sandboxed Python/`SymPy` `<tool_call>` inference (`ua-infer`).
- [eval_suite/run_eval_suite.py](eval_suite/run_eval_suite.py) — 7-Gate evaluator (Stage 1 vs Stage 2 ablation, STEM/Math w/ vs w/o tools, negative tool-trigger calibration, History, Biology, Social, Instructions, RAG abstention, `training_metrics.csv`).
- [ATTRIBUTION.md](ATTRIBUTION.md) & [MODEL_CARD.md](MODEL_CARD.md) — Tier 1/Tier 2 dataset credits, privacy posture, architecture, and limitations.
- [configs/mvp_1b_pretrain.yaml](configs/mvp_1b_pretrain.yaml), [configs/stage1_pretrain.yaml](configs/stage1_pretrain.yaml), [configs/stage2_anneal.yaml](configs/stage2_anneal.yaml) — Pinned Levanter configs (1B MVP pilot, 90B Stage 1, 10B Stage 2).
- [configs/eval_harness.sh](configs/eval_harness.sh) — `lm-evaluation-harness` benchmark runner (`arc_easy`, `arc_challenge`, `mmlu`, `humaneval`, `mbpp`).
- [notebooks/Unrealistic_Alpha_Kaggle_Trainer.ipynb](notebooks/Unrealistic_Alpha_Kaggle_Trainer.ipynb) — **Master turn-key Kaggle notebook** (CPU data prep + TPU v5e-8 pretraining + EasyDeL SFT/DPO + evals).
- [notebooks/01_kaggle_cpu_data_prep.ipynb](notebooks/01_kaggle_cpu_data_prep.ipynb), [02_kaggle_tpu_v5e8_train.ipynb](notebooks/02_kaggle_tpu_v5e8_train.ipynb), [03_kaggle_tpu_post_train.ipynb](notebooks/03_kaggle_tpu_post_train.ipynb), [04_kaggle_pilot_infer_and_eval.ipynb](notebooks/04_kaggle_pilot_infer_and_eval.ipynb) — Modular per-stage Kaggle notebooks.

## 3. Local Quickstart & Verification

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
pytest -v
```

Run an offline end-to-end smoke test (custom BPE tokenizer + deterministic 2,048-token shard packing + provenance card):

```bash
.venv/bin/ua-train-tokenizer --mode smoke --output-dir artifacts/smoke_tok
.venv/bin/ua-prep-shards --tokenizer artifacts/smoke_tok/tokenizer.json --output-dir artifacts/smoke_shards --mode smoke --sequences-per-shard 8 --max-shards 2
```
