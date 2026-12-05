# Data Attribution & Provenance Disclosure — Unrealistic-Alpha (`449.1M`)

Unrealistic-Alpha (`unrealistic-alpha-450m` and `unrealistic-alpha-450m-tokenizer`) is trained on curated datasets selected to avoid `CC-BY-SA` copyleft, `NC` non-commercial restrictions, proprietary chat/frontier-model Terms of Service outputs, and unverified web crawls.

- **Public Artifacts (`Apache-2.0`):** Model weights (`DoctorJhatka/unrealistic-alpha-450m`), custom tokenizer (`DoctorJhatka/unrealistic-alpha-450m-tokenizer`), codebase, `DATA_PROVENANCE.md`, and this `ATTRIBUTION.md`.
- **Private Training Corpus Repo (`DoctorJhatka/unrealistic-alpha-60b`):** Kept **private** for training infrastructure runs so third-party `CC-BY` raw training shards are not redistributed publicly.
- **Row-Level Audit Ledger (`data_manifest.jsonl`):** Records `doc_id`, `source`, `hf_id`, `upstream_source_id`, `raw_license_evidence`, `license`, `provenance_tier`, `filter_decision`, `transform_stage`, `token_count`, and `text_sha256_16` for every accepted document.

---

## Tier 1 — Public Domain / `CC0` / `MIT` / `Apache-2.0` / `BSD` / First-Party Sources

| Dataset / Origin | License / Basis | Role |
|---|---|---|
| `EleutherAI/proof-pile-2` (`algebraic-stack`) | `MIT` / `Apache-2.0` / `BSD` (per-repo `detected_licenses` enforced) | Symbolic math & formal proof code (`SymPy`, `Lean`, `Coq`, `Isabelle`, `Sage`) |
| First-party `SymPy`/`SciPy` generator (`math_synth.py`) | `Apache-2.0` (first-party) | Pure & applied math derivations, `<tool_call>` Python traces & negative calibration |
| `common-pile/stackv2_edu_filtered` | `MIT` / `Apache-2.0` / `BSD` / `CC0-1.0` / `Unlicense` | Educational Python, JS/TS, C, C++, C#, Rust, Java, Swift, SQL, Go, Shell, PHP, Markdown |
| `common-pile/stackv2` (`documents/*.gz`) | Blue Oak Permissive (`MIT` / `Apache-2.0` / `BSD` / `CC0-1.0` / `ISC` / `Unlicense`) | Real-world Web Dev (`HTML`, `CSS`, `SCSS`, `TSX`, `JS`, `TS`), `Assembly`, `C`/`C++`/`C#`/`Rust`/`Java`/`Swift`/`Python` (`is_generated`/`is_vendor` excluded) |
| `common-pile/stackv2_html_filtered` | `MIT` / `Apache-2.0` / `BSD` / `CC0-1.0` / `Unlicense` | Clean Web Dev `HTML` documents |
| `common-pile/github_archive_filtered` | `MIT` / `BSD` / `Apache-2.0` | Permissive software issues & PR debugging dialogue |
| `common-pile/python_enhancement_proposals` | `Public Domain` | Python technical design specifications |
| `PleIAs/US-PD-Newspapers` | `CC0-1.0` (Library of Congress Chronicling America, 1690–1963) | Primary-source historical reporting |
| `common-pile/library_of_congress` | `Public Domain` | Historical books, biographies, and primary sources |
| `common-pile/pre_1929_books_filtered` | `Public Domain` | Pre-1929 US Public Domain books & classics |
| `common-pile/usgpo_filtered` | `Public Domain` | Official US Government Publishing Office archives |
| `common-pile/caselaw_access_project_filtered` | `Public Domain` | Harvard Law / CourtListener US judicial opinions |
| `common-pile/regulations_filtered` | `Public Domain` | US federal regulatory rule texts |
| `common-pile/project_gutenberg_filtered` | `Public Domain` | Public domain English literature |
| `common-pile/ubuntu_irc_filtered` | `Public Domain` | Multi-turn everyday human Q&A & troubleshooting |
| `PleIAs/SEC` | `CC0-1.0` | EDGAR Form 10-K filings (1993–2024) |
| `HuggingFaceTB/cosmopedia` (`openstax`, `stanford`) | `Apache-2.0` (`Mixtral-8x7B-Instruct-v0.1` on OpenStax/Stanford topics) | Academic textbook narrative reinforcement |
| `OpenAssistant/oasst1` & `OpenAssistant/oasst2` (SFT & DPO) | `Apache-2.0` (`lang == "en"`, `synthetic == False`, `review_result == True`, full vetted root chain) | Human multi-turn dialogue & human preference pairs |
| `openai/gsm8k` (`main` `train`, SFT) | `MIT` | Crowdsourced math word problem rationales |

---

## Tier 2 — Attribution-Bearing Institutional Sources (`CC-BY` / `ODC-BY` / NASA Public Use)

Used for training with full source-level attribution preserved below and per-row provenance retained in `data_manifest.jsonl`:

| Dataset / Origin | License / Terms | Credit / Attribution |
|---|---|---|
| `HuggingFaceTB/openstax_paragraphs` (`language == "en"`, ordered chapters) | `CC-BY-4.0` | Credit: **OpenStax / Rice University** (`https://openstax.org/`) across Calculus Vol 1–3, Prealgebra–Precalculus, Statistics, University Physics Vol 1–3, Chemistry 2e, Biology 2e, Concepts of Biology, Microbiology, Astronomy 2e, World History Vol 1–2, U.S. History, American Government, Economics, Psychology, Sociology, and Philosophy. |
| `common-pile/libretexts_filtered` | `CC-BY-4.0` (per-row non-SA enforced) | Credit: **LibreTexts** (`https://libretexts.org/`) and contributing textbook authors via The Common Pile v0.1 (`arXiv:2506.05209`). |
| `common-pile/pressbooks_filtered` | `CC-BY-4.0` (per-row enforced) | Credit: **Pressbooks** open textbook authors via Common Pile v0.1. |
| `common-pile/oercommons_filtered` | `Public Domain` / `CC-BY` (per-row enforced) | Credit: **OER Commons** educators via Common Pile v0.1. |
| `common-pile/arxiv_papers_filtered` | `CC-BY-3.0` / `CC-BY-4.0` / `CC0-1.0` / `Public Domain` (`by-sa` dropped) | Credit: **arXiv** paper authors (`provenance` / `url` preserved per row in manifest) via Common Pile v0.1. |
| `common-pile/peS2o_filtered` (`pes2o_stem_bio_capped`) | `ODC-BY` / `CC-BY` / `CC0` (Physical STEM primary, clinical Medicine blocked, Bio-only capped `<= 20%`) | Credit: **Allen Institute for AI (`peS2o` / S2ORC)** and original open-access authors via Common Pile v0.1. |
| `common-pile/uspto_filtered` | `CC-BY-4.0` | Credit: **USPTO** / Google Patents Public Data text extraction via Common Pile v0.1. |
| `hsilvosa/nasa-ntrs-aerospace` (`documents`) | `GOV_PUBLIC_USE_PERMITTED` / `PUBLIC_USE_PERMITTED` / `GOV_PERMITTED` (checked per row) | Credit: **NASA Technical Reports Server (NTRS)** via `hsilvosa/nasa-ntrs-aerospace`. |
| `common-pile/doab_filtered` | `CC-BY-3.0` / `CC-BY-4.0` (per-row enforced) | Credit: **Directory of Open Access Books (DOAB)** peer-reviewed authors via Common Pile v0.1. |
| `common-pile/data_provenance_initiative_filtered` (`dpi_non_sa`) | Mixed subset (`Apache-2.0` / `MIT` / `CC0` / `CC-BY-3.0` / `CC-BY-4.0`; all `by-sa` rows rejected) | Credit: **Data Provenance Initiative**, Cohere For AI (`aya-english`), FLAN / `AgentInstruct` authors via Common Pile v0.1 (`dataset_id` logged per row). |
