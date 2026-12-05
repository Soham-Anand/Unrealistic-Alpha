"""Core architecture, parameter counting, and data mixture definitions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    """TPU-aligned 450M dense decoder specification (all matrix dims % 128 == 0)."""

    name: str = "unrealistic-alpha-450m"
    vocab_size: int = 49_152  # 384 * 128
    seq_len: int = 2_048  # 16 * 128
    hidden_dim: int = 1_024  # 8 * 128
    intermediate_dim: int = 3_968  # 31 * 128 (SwiGLU)
    num_layers: int = 26
    num_heads: int = 8  # head_dim = 128
    num_kv_heads: int = 4  # 2:1 GQA
    rope_theta: float = 100_000.0  # Future-proofs 4k+ context extension without changing params
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = True
    dtype: str = "bfloat16"

    @property
    def head_dim(self) -> int:
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        return self.hidden_dim // self.num_heads

    def validate_tpu_alignment(self, multiple: int = 128) -> None:
        """Verify critical matrix dimensions are multiples of 128 for TPU v5e MXU."""
        dims = {
            "vocab_size": self.vocab_size,
            "seq_len": self.seq_len,
            "hidden_dim": self.hidden_dim,
            "intermediate_dim": self.intermediate_dim,
            "head_dim": self.head_dim,
        }
        bad = {k: v for k, v in dims.items() if v % multiple != 0}
        if bad:
            raise ValueError(f"Dimensions not aligned to {multiple}: {bad}")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")

    def count_parameters(self) -> dict[str, int]:
        """Return exact analytical parameter breakdown for the dense Llama-style decoder."""
        d = self.hidden_dim
        kv_dim = self.head_dim * self.num_kv_heads

        embed_params = self.vocab_size * d
        lm_head_params = 0 if self.tie_word_embeddings else self.vocab_size * d

        attn_per_layer = (d * d) + (d * kv_dim) + (d * kv_dim) + (d * d)
        mlp_per_layer = 3 * d * self.intermediate_dim
        norm_per_layer = 2 * d

        per_layer = attn_per_layer + mlp_per_layer + norm_per_layer
        layers_total = self.num_layers * per_layer
        final_norm = d

        total = embed_params + lm_head_params + layers_total + final_norm
        return {
            "embeddings": embed_params,
            "lm_head": lm_head_params,
            "attention_total": self.num_layers * attn_per_layer,
            "mlp_total": self.num_layers * mlp_per_layer,
            "norms_total": self.num_layers * norm_per_layer + final_norm,
            "total": total,
        }

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["head_dim"] = self.head_dim
        data["parameter_breakdown"] = self.count_parameters()
        return data


@dataclass(frozen=True)
class SourceSpec:
    """A single curated dataset source with strict license metadata and Stage 1/2 weights."""

    name: str
    hf_id: str
    hf_config: str | None
    split: str
    bucket: str  # math | science_bio | code | history | social_inst | post_train
    weight: float
    declared_license: str
    text_column: str = "text"
    quality_filter: str = "standard"  # standard | stackv2_edu | common_pile_arxiv | pes2o_stem_bio_capped | nasa_ntrs | dpi_non_sa | openstax_en | proof_pile | youtube_commons
    hf_data_files: str | None = None
    annealing: bool = False
    stage2_weight: float | None = None
    provenance_tier: str = "tier2_attribution"  # tier1_pd_permissive | tier2_attribution | mixed_tier1_tier2


def extract_source_text(row: dict[str, Any], src: SourceSpec) -> str:
    """Extract normalized document text from a streamed HF row (handles chat messages too)."""
    if src.text_column == "messages" and isinstance(row.get("messages"), list):
        turns: list[str] = []
        for msg in row["messages"]:
            if not isinstance(msg, dict):
                continue
            content = str(msg.get("content") or "").strip()
            if not content:
                continue
            role = "User" if str(msg.get("role", "")).lower() == "user" else "Assistant"
            turns.append(f"{role}: {content}")
        return "\n\n".join(turns)
    val = row.get(src.text_column)
    return val if isinstance(val, str) else ""


_OPENSTAX_MATH_KEYWORDS: tuple[str, ...] = (
    "algebra",
    "calculus",
    "statistics",
    "mathematics",
    "trigonometry",
)
_OPENSTAX_SCIENCE_BIO_KEYWORDS: tuple[str, ...] = (
    "physics",
    "chemistry",
    "biology",
    "microbiology",
    "anatomy",
    "physiology",
    "astronomy",
)


def classify_openstax_book(book_title: str) -> str:
    """Route English OpenStax textbooks deterministically into math, science_bio, or history_social."""
    lowered = book_title.strip().lower()
    if any(kw in lowered for kw in _OPENSTAX_MATH_KEYWORDS):
        return "openstax_math"
    if any(kw in lowered for kw in _OPENSTAX_SCIENCE_BIO_KEYWORDS):
        return "openstax_science_bio"
    return "openstax_history_social"


def _normalize_repo_row_metadata(row: dict[str, Any]) -> dict[str, Any]:
    """Ensure nested Common-Pile/Pile metadata dicts expose detected_licenses consistently."""
    meta = row.get("meta")
    if isinstance(meta, dict) and "metadata" not in row:
        merged_meta = dict(meta)
        if "detected_licenses" not in merged_meta and meta.get("max_stars_repo_licenses"):
            merged_meta["detected_licenses"] = meta["max_stars_repo_licenses"]
        row["metadata"] = merged_meta
    return row


def _iter_openstax_chapter_docs(src: SourceSpec, seed: int):
    """Stream English OpenStax textbooks chapter-by-chapter in ordered section/paragraph sequence."""
    import json
    import random
    from huggingface_hub import hf_hub_download

    local_path = hf_hub_download("HuggingFaceTB/openstax_paragraphs", "openstax_books.jsonl", repo_type="dataset")
    books: list[dict[str, Any]] = []
    with open(local_path, "r", encoding="utf-8", errors="replace") as raw_f:
        for line in raw_f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if (
                str(row.get("language") or "").strip().lower() == "en"
                and classify_openstax_book(str(row.get("book_title") or "")) == src.name
            ):
                books.append(row)
    random.Random(seed).shuffle(books)

    for book in books:
        book_title = str(book.get("book_title") or "OpenStax").strip()
        chapters = book.get("chapters") or []
        for ch_idx, chapter in enumerate(chapters):
            if not isinstance(chapter, dict):
                continue
            ch_title = str(chapter.get("title") or "").strip()
            parts: list[str] = [f"# {book_title}"]
            if ch_title:
                parts.append(f"## {ch_title}")
            abstract = chapter.get("abstract")
            if isinstance(abstract, str) and abstract.strip() and abstract.strip().lower() != "none":
                parts.append(abstract.strip())
            for sec in chapter.get("sections") or []:
                if not isinstance(sec, dict):
                    continue
                sec_title = sec.get("title")
                para = sec.get("paragraph")
                if not isinstance(para, str) or not para.strip() or para.strip().lower() == "none":
                    continue
                if isinstance(sec_title, str) and sec_title.strip() and sec_title.strip().lower() != "none":
                    parts.append(f"### {sec_title.strip()}\n{para.strip()}")
                else:
                    parts.append(para.strip())
            chapter_text = "\n\n".join(parts)
            if len(parts) > 2:
                yield {
                    "text": chapter_text,
                    "language": "en",
                    "license": "CC-BY-4.0",
                    "book_title": book_title,
                    "chapter_title": ch_title or f"Chapter {ch_idx + 1}",
                    "provenance": "openstax.org",
                }


def _iter_parquet_hub_repo(
    src_or_repo: SourceSpec | str,
    seed: int,
    declared_license: str = "",
):
    """Stream Parquet HF repos file-by-file with low-memory PyArrow batches and network retries."""
    import random
    import time
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    if isinstance(src_or_repo, SourceSpec):
        repo_id = src_or_repo.hf_id
        declared_lic = src_or_repo.declared_license
        hf_config = src_or_repo.hf_config
    else:
        repo_id = src_or_repo
        declared_lic = declared_license
        hf_config = None

    path_prefix: str | None = None
    columns: list[str] | None = ["text"]
    set_license_fallback = True
    if repo_id == "hsilvosa/nasa-ntrs-aerospace":
        path_prefix = "data/documents"
        columns = ["doc_id", "title", "copyright_determination", "ntrs_url", "markdown_text"]
        set_license_fallback = False
    elif repo_id == "HuggingFaceTB/cosmopedia" and hf_config:
        path_prefix = f"data/{hf_config}"
        columns = ["text", "prompt", "format", "audience"]

    api = HfApi()
    fs = HfFileSystem()
    tree_kwargs: dict[str, Any] = {"recursive": True, "repo_type": "dataset"}
    if path_prefix:
        tree_kwargs["path_in_repo"] = path_prefix
    files = sorted(
        f.rfilename
        for f in api.list_repo_tree(repo_id, **tree_kwargs)
        if getattr(f, "rfilename", "").endswith(".parquet")
    )
    random.Random(seed).shuffle(files)
    for rel_path in files:
        uri = f"datasets/{repo_id}/{rel_path}"
        for attempt in range(3):
            try:
                with fs.open(uri, "rb") as fh:
                    pf = pq.ParquetFile(fh)
                    for batch in pf.iter_batches(batch_size=16, columns=columns, use_threads=False):
                        for row in batch.to_pylist():
                            if set_license_fallback and not row.get("license"):
                                row["license"] = declared_lic
                            row.setdefault("provenance", row.get("ntrs_url") or f"{repo_id}/{rel_path}")
                            yield row
                break
            except (OSError, TimeoutError, EOFError) as exc:
                if attempt == 2:
                    print(f"[stream] Warning: skipping parquet shard {uri} after retries ({exc})")
                else:
                    time.sleep(2.0 * (attempt + 1))


def _iter_single_gz_jsonl_file(fs: Any, uri: str):
    """Stream one remote .json.gz / .jsonl.gz file line-by-line with retry on transient disconnects."""
    import gzip
    import io
    import json
    import time

    for attempt in range(3):
        try:
            with fs.open(uri, "rb") as raw_f, io.BufferedReader(raw_f, buffer_size=512 * 1024) as buf_f, gzip.GzipFile(
                fileobj=buf_f
            ) as gz:
                for line in io.TextIOWrapper(gz, encoding="utf-8", errors="replace"):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield _normalize_repo_row_metadata(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            return
        except (OSError, TimeoutError, EOFError, gzip.BadGzipFile) as exc:
            if attempt == 2:
                print(f"[stream] Warning: skipping gz shard {uri} after retries ({exc})")
                return
            time.sleep(2.0 * (attempt + 1))


def _iter_gz_jsonl_hub_repo(
    repo_id: str,
    seed: int,
    path_glob: str | None = None,
    interleave_files: int = 1,
):
    """Stream .json.gz / .jsonl.gz HF repos via lightweight shuffled-file streaming (low RAM)."""
    import random
    from huggingface_hub import HfApi, HfFileSystem

    fs = HfFileSystem()
    if path_glob:
        uris = sorted(
            path if path.startswith("datasets/") else f"datasets/{repo_id}/{path.lstrip('/')}"
            for path in fs.glob(f"datasets/{repo_id}/{path_glob.lstrip('/')}")
        )
    else:
        api = HfApi()
        uris = sorted(
            f"datasets/{repo_id}/{f.rfilename}"
            for f in api.list_repo_tree(repo_id, recursive=True, repo_type="dataset")
            if getattr(f, "rfilename", "").endswith((".json.gz", ".jsonl.gz"))
            and "attributes/" not in f.rfilename
            and not f.rfilename.startswith("raw/")
            and "/raw/" not in f.rfilename
        )
    random.Random(seed).shuffle(uris)
    if not uris:
        return

    if interleave_files <= 1 or len(uris) == 1:
        for uri in uris:
            yield from _iter_single_gz_jsonl_file(fs, uri)
        return

    uri_iter = iter(uris)
    active: list[Any] = []
    for _ in range(min(interleave_files, len(uris))):
        active.append(_iter_single_gz_jsonl_file(fs, next(uri_iter)))

    idx = 0
    while active:
        idx %= len(active)
        try:
            yield next(active[idx])
            idx += 1
        except StopIteration:
            next_uri = next(uri_iter, None)
            if next_uri is not None:
                active[idx] = _iter_single_gz_jsonl_file(fs, next_uri)
                idx += 1
            else:
                active.pop(idx)


def load_hf_source_stream(src: SourceSpec, seed: int, buffer_size: int = 256):
    """Open a streaming source for a SourceSpec without Arrow shuffle-buffer memory spikes."""
    if src.hf_id == "first_party_sympy":
        from unrealistic_alpha.math_synth import iter_sympy_pretrain_documents

        return iter_sympy_pretrain_documents(seed=seed)
    if src.hf_id == "HuggingFaceTB/openstax_paragraphs":
        return _iter_openstax_chapter_docs(src, seed=seed)
    if src.hf_id.startswith("PleIAs/") or src.hf_id in {"hsilvosa/nasa-ntrs-aerospace", "HuggingFaceTB/cosmopedia"}:
        return _iter_parquet_hub_repo(src, seed=seed)
    if src.hf_data_files and src.hf_data_files.endswith(".jsonl.zst"):
        return _iter_zst_jsonl_hub_glob(src.hf_data_files, seed=seed)
    if src.hf_id.startswith("common-pile/") or (src.hf_data_files and src.hf_data_files.endswith(".gz")):
        interleave = 4 if src.hf_id in {"common-pile/stackv2", "common-pile/stackv2_edu_filtered"} else 1
        return _iter_gz_jsonl_hub_repo(src.hf_id, seed=seed, path_glob=src.hf_data_files, interleave_files=interleave)

    from datasets import load_dataset

    kwargs: dict[str, object] = {"split": src.split, "streaming": True}
    if src.hf_config:
        kwargs["name"] = src.hf_config
    if src.hf_data_files:
        kwargs["data_files"] = src.hf_data_files
    return load_dataset(src.hf_id, **kwargs).shuffle(seed=seed, buffer_size=min(buffer_size, 32))


def _iter_zst_jsonl_hub_glob(glob_uri: str, seed: int):
    """Stream heterogeneous .jsonl.zst files from Hugging Face Hub without Arrow schema lock-in."""
    import io
    import json
    import random
    import time

    import zstandard as zstd
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = sorted(fs.glob(glob_uri))
    random.Random(seed).shuffle(files)
    for path in files:
        for attempt in range(3):
            try:
                with fs.open(path, "rb") as raw_f, io.BufferedReader(
                    raw_f, buffer_size=512 * 1024
                ) as buf_f, zstd.ZstdDecompressor().stream_reader(buf_f) as reader:
                    for line in io.TextIOWrapper(reader, encoding="utf-8", errors="replace"):
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            yield _normalize_repo_row_metadata(json.loads(line))
                        except json.JSONDecodeError:
                            continue
                break
            except (OSError, TimeoutError, EOFError, zstd.ZstdError) as exc:
                if attempt == 2:
                    print(f"[stream] Warning: skipping zst shard {path} after retries ({exc})")
                else:
                    time.sleep(2.0 * (attempt + 1))


TARGET_CODE_LANGUAGES: frozenset[str] = frozenset(
    {
        "Python",
        "Markdown",
        "C",
        "C++",
        "C#",
        "Rust",
        "Java",
        "Swift",
        "Assembly",
        "JavaScript",
        "TypeScript",
        "TSX",
        "HTML",
        "CSS",
        "SCSS",
        "SQL",
        "Go",
        "Shell",
        "PHP",
    }
)
# Physical Sciences, Math, CS Theory, Electrical/Control Eng (eess.*), Aerospace/Fluids, Materials, Geophysics & Optics
TARGET_ARXIV_PREFIXES: tuple[str, ...] = (
    "math.",
    "math-ph",
    "stat.",
    "cs.",
    "eess.",
    "physics.",
    "quant-ph",
    "cond-mat",
    "astro-ph",
    "hep-th",
    "hep-ph",
    "hep-ex",
    "hep-lat",
    "nucl-th",
    "nucl-ex",
    "gr-qc",
    "nlin.",
)
EXCLUDED_ARXIV_PREFIXES: tuple[str, ...] = ("q-bio.",)

PES2O_TARGET_FIELDS: frozenset[str] = frozenset(
    {
        "Physics",
        "Mathematics",
        "Computer Science",
        "Engineering",
        "Materials Science",
        "Chemistry",
        "Geology",
        "Environmental Science",
    }
)
PES2O_SPARSE_BIO_FIELDS: frozenset[str] = frozenset({"Biology", "Medicine", "Agricultural and Food Sciences"})

# Audited 30-source zero-SA / zero-NC / zero-OpenAI-ToS Stage 1 & Stage 2 mixture (Plan v2.2: Web Dev + Multi-Lang Code Upgrade).
STAGE1_SOURCES: tuple[SourceSpec, ...] = (
    # --- Pure & Applied Mathematics (16% Stage 1 | 28% Stage 2 + arXiv/LibreTexts math) ---
    SourceSpec(
        name="proof_pile_2",
        hf_id="json",
        hf_config=None,
        split="train",
        bucket="math",
        weight=0.11,
        stage2_weight=0.16,
        declared_license="MIT/Apache-2.0/BSD",
        text_column="text",
        quality_filter="proof_pile",
        hf_data_files="hf://datasets/EleutherAI/proof-pile-2/algebraic-stack/train/*.jsonl.zst",
        annealing=True,
        provenance_tier="tier1_pd_permissive",
    ),
    SourceSpec(
        name="openstax_math",
        hf_id="HuggingFaceTB/openstax_paragraphs",
        hf_config=None,
        split="train",
        bucket="math",
        weight=0.01,
        stage2_weight=0.02,
        declared_license="CC-BY-4.0",
        text_column="text",
        quality_filter="openstax_en",
        annealing=True,
        provenance_tier="tier2_attribution",
    ),
    SourceSpec(
        name="sympy_math_derivations",
        hf_id="first_party_sympy",
        hf_config=None,
        split="train",
        bucket="math",
        weight=0.04,
        stage2_weight=0.10,
        declared_license="Apache-2.0",
        text_column="text",
        quality_filter="standard",
        annealing=True,
        provenance_tier="tier1_pd_permissive",
    ),
    # --- Major Sciences, Engineering & Basic Biology (31% Stage 1 | 31% Stage 2) ---
    SourceSpec(
        name="common_pile_arxiv",
        hf_id="common-pile/arxiv_papers_filtered",
        hf_config=None,
        split="train",
        bucket="science_bio",
        weight=0.08,
        stage2_weight=0.09,
        declared_license="CC-BY/CC0/Public Domain",
        text_column="text",
        quality_filter="common_pile_arxiv",
        annealing=True,
        provenance_tier="mixed_tier1_tier2",
    ),
    SourceSpec(
        name="uspto_patents",
        hf_id="common-pile/uspto_filtered",
        hf_config=None,
        split="train",
        bucket="science_bio",
        weight=0.05,
        stage2_weight=0.02,
        declared_license="CC-BY-4.0",
        text_column="text",
        annealing=True,
        provenance_tier="tier2_attribution",
    ),
    SourceSpec(
        name="pes2o_stem_bio_capped",
        hf_id="common-pile/peS2o_filtered",
        hf_config=None,
        split="train",
        bucket="science_bio",
        weight=0.06,
        stage2_weight=0.04,
        declared_license="ODC-BY/CC-BY/CC0",
        text_column="text",
        quality_filter="pes2o_stem_bio_capped",
        annealing=True,
        provenance_tier="tier2_attribution",
    ),
    SourceSpec(
        name="openstax_libretexts",
        hf_id="common-pile/libretexts_filtered",
        hf_config=None,
        split="train",
        bucket="science_bio",
        weight=0.05,
        stage2_weight=0.08,
        declared_license="CC-BY-4.0",
        text_column="text",
        annealing=True,
        provenance_tier="tier2_attribution",
    ),
    SourceSpec(
        name="openstax_science_bio",
        hf_id="HuggingFaceTB/openstax_paragraphs",
        hf_config=None,
        split="train",
        bucket="science_bio",
        weight=0.01,
        stage2_weight=0.01,
        declared_license="CC-BY-4.0",
        text_column="text",
        quality_filter="openstax_en",
        annealing=True,
        provenance_tier="tier2_attribution",
    ),
    SourceSpec(
        name="nasa_ntrs_aerospace",
        hf_id="hsilvosa/nasa-ntrs-aerospace",
        hf_config="documents",
        split="train",
        bucket="science_bio",
        weight=0.02,
        stage2_weight=0.03,
        declared_license="Public Domain",
        text_column="markdown_text",
        quality_filter="nasa_ntrs",
        annealing=True,
        provenance_tier="tier2_attribution",
    ),
    SourceSpec(
        name="pressbooks_oer",
        hf_id="common-pile/pressbooks_filtered",
        hf_config=None,
        split="train",
        bucket="science_bio",
        weight=0.01,
        stage2_weight=0.01,
        declared_license="CC-BY-4.0",
        text_column="text",
        annealing=True,
        provenance_tier="tier2_attribution",
    ),
    SourceSpec(
        name="oercommons",
        hf_id="common-pile/oercommons_filtered",
        hf_config=None,
        split="train",
        bucket="science_bio",
        weight=0.01,
        stage2_weight=0.01,
        declared_license="Public Domain/CC-BY",
        text_column="text",
        annealing=True,
        provenance_tier="mixed_tier1_tier2",
    ),
    SourceSpec(
        name="cosmopedia_openstax",
        hf_id="HuggingFaceTB/cosmopedia",
        hf_config="openstax",
        split="train",
        bucket="science_bio",
        weight=0.01,
        stage2_weight=0.01,
        declared_license="Apache-2.0",
        text_column="text",
        annealing=True,
        provenance_tier="tier1_pd_permissive",
    ),
    SourceSpec(
        name="cosmopedia_stanford",
        hf_id="HuggingFaceTB/cosmopedia",
        hf_config="stanford",
        split="train",
        bucket="science_bio",
        weight=0.01,
        stage2_weight=0.01,
        declared_license="Apache-2.0",
        text_column="text",
        annealing=True,
        provenance_tier="tier1_pd_permissive",
    ),
    # --- Programming, Web Dev & Systems (25% Stage 1 | 22% Stage 2) ---
    SourceSpec(
        name="stackv2_edu_filtered",
        hf_id="common-pile/stackv2_edu_filtered",
        hf_config=None,
        split="train",
        bucket="code",
        weight=0.16,
        stage2_weight=0.13,
        declared_license="MIT/Apache-2.0/BSD/CC0-1.0/Unlicense",
        text_column="text",
        quality_filter="stackv2_edu",
        annealing=True,
        provenance_tier="tier1_pd_permissive",
    ),
    SourceSpec(
        name="stackv2_broad",
        hf_id="common-pile/stackv2",
        hf_config=None,
        split="train",
        bucket="code",
        weight=0.03,
        stage2_weight=0.03,
        declared_license="MIT/Apache-2.0/BSD/CC0-1.0/ISC/Unlicense",
        text_column="text",
        quality_filter="stackv2_edu",
        hf_data_files="documents/*.gz",
        annealing=True,
        provenance_tier="tier1_pd_permissive",
    ),
    SourceSpec(
        name="stackv2_html_filtered",
        hf_id="common-pile/stackv2_html_filtered",
        hf_config=None,
        split="train",
        bucket="code",
        weight=0.02,
        stage2_weight=0.02,
        declared_license="MIT/Apache-2.0/BSD/CC0-1.0/Unlicense",
        text_column="text",
        quality_filter="stackv2_edu",
        annealing=True,
        provenance_tier="tier1_pd_permissive",
    ),
    SourceSpec(
        name="github_archive_filtered",
        hf_id="common-pile/github_archive_filtered",
        hf_config=None,
        split="train",
        bucket="code",
        weight=0.03,
        stage2_weight=0.03,
        declared_license="MIT/BSD/Apache-2.0",
        text_column="text",
        annealing=True,
        provenance_tier="tier1_pd_permissive",
    ),
    SourceSpec(
        name="python_peps",
        hf_id="common-pile/python_enhancement_proposals",
        hf_config=None,
        split="train",
        bucket="code",
        weight=0.01,
        stage2_weight=0.01,
        declared_license="Public Domain",
        text_column="text",
        hf_data_files="v0/documents/*.jsonl.gz",
        annealing=True,
        provenance_tier="tier1_pd_permissive",
    ),
    # --- Vast History, Civics & Humanities (14% Stage 1 | 9% Stage 2) ---
    SourceSpec(
        name="us_pd_newspapers",
        hf_id="PleIAs/US-PD-Newspapers",
        hf_config=None,
        split="train",
        bucket="history",
        weight=0.03,
        declared_license="CC0-1.0",
        text_column="text",
        provenance_tier="tier1_pd_permissive",
    ),
    SourceSpec(
        name="library_of_congress",
        hf_id="common-pile/library_of_congress",
        hf_config=None,
        split="train",
        bucket="history",
        weight=0.04,
        stage2_weight=0.03,
        declared_license="Public Domain",
        text_column="text",
        annealing=True,
        provenance_tier="tier1_pd_permissive",
    ),
    SourceSpec(
        name="pre_1929_books",
        hf_id="common-pile/pre_1929_books_filtered",
        hf_config=None,
        split="train",
        bucket="history",
        weight=0.02,
        declared_license="Public Domain",
        text_column="text",
        provenance_tier="tier1_pd_permissive",
    ),
    SourceSpec(
        name="doab_humanities",
        hf_id="common-pile/doab_filtered",
        hf_config=None,
        split="train",
        bucket="history",
        weight=0.02,
        stage2_weight=0.03,
        declared_license="CC-BY-4.0",
        text_column="text",
        annealing=True,
        provenance_tier="tier2_attribution",
    ),
    SourceSpec(
        name="openstax_history_social",
        hf_id="HuggingFaceTB/openstax_paragraphs",
        hf_config=None,
        split="train",
        bucket="history",
        weight=0.01,
        stage2_weight=0.02,
        declared_license="CC-BY-4.0",
        text_column="text",
        quality_filter="openstax_en",
        annealing=True,
        provenance_tier="tier2_attribution",
    ),
    SourceSpec(
        name="usgpo_gov",
        hf_id="common-pile/usgpo_filtered",
        hf_config=None,
        split="train",
        bucket="history",
        weight=0.01,
        stage2_weight=0.01,
        declared_license="Public Domain",
        text_column="text",
        annealing=True,
        provenance_tier="tier1_pd_permissive",
    ),
    SourceSpec(
        name="caselaw_access_project",
        hf_id="common-pile/caselaw_access_project_filtered",
        hf_config=None,
        split="train",
        bucket="history",
        weight=0.01,
        declared_license="Public Domain",
        text_column="text",
        provenance_tier="tier1_pd_permissive",
    ),
    # --- Social Life, Everyday Q&A & Complex Instructions (14% Stage 1 | 10% Stage 2) ---
    SourceSpec(
        name="dpi_non_sa",
        hf_id="common-pile/data_provenance_initiative_filtered",
        hf_config=None,
        split="train",
        bucket="social_inst",
        weight=0.06,
        stage2_weight=0.08,
        declared_license="Apache-2.0/MIT/CC0/CC-BY",
        text_column="text",
        quality_filter="dpi_non_sa",
        annealing=True,
        provenance_tier="mixed_tier1_tier2",
    ),
    SourceSpec(
        name="project_gutenberg",
        hf_id="common-pile/project_gutenberg_filtered",
        hf_config=None,
        split="train",
        bucket="social_inst",
        weight=0.04,
        declared_license="Public Domain",
        text_column="text",
        provenance_tier="tier1_pd_permissive",
    ),
    SourceSpec(
        name="ubuntu_irc",
        hf_id="common-pile/ubuntu_irc_filtered",
        hf_config=None,
        split="train",
        bucket="social_inst",
        weight=0.02,
        declared_license="Public Domain",
        text_column="text",
        provenance_tier="tier1_pd_permissive",
    ),
    SourceSpec(
        name="regulations_gov",
        hf_id="common-pile/regulations_filtered",
        hf_config=None,
        split="train",
        bucket="social_inst",
        weight=0.01,
        stage2_weight=0.02,
        declared_license="Public Domain",
        text_column="text",
        annealing=True,
        provenance_tier="tier1_pd_permissive",
    ),
    SourceSpec(
        name="sec_filings",
        hf_id="PleIAs/SEC",
        hf_config=None,
        split="train",
        bucket="social_inst",
        weight=0.01,
        declared_license="CC0-1.0",
        text_column="text",
        provenance_tier="tier1_pd_permissive",
    ),
)

DEFAULT_MODEL_SPEC = ModelSpec()
