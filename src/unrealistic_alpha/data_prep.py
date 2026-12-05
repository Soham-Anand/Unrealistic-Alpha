"""Deterministic Kaggle CPU data-prep, license filtering, and 2,048-token shard packing."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import resource
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import zstandard as zstd
from tokenizers import Tokenizer

from unrealistic_alpha.config import STAGE1_SOURCES, SourceSpec
from unrealistic_alpha.provenance import ProvenanceTracker, extract_provenance_metadata, passes_text_quality
from unrealistic_alpha.tokenizer import SMOKE_CORPUS


@dataclass
class PackedSequence:
    """A single fixed-length packed training sequence with per-token document IDs."""

    input_ids: list[int]
    doc_ids: list[int]
    sources: list[str]


def pack_documents_into_sequences(
    doc_stream: Iterator[tuple[str, list[int]]],
    seq_len: int,
    eos_token_id: int,
) -> Iterator[PackedSequence]:
    """Pack variable-length tokenized docs into exact seq_len blocks with document boundaries.

    Every document is terminated with ``eos_token_id`` (<|endoftext|>). ``doc_ids`` increments at
    each document boundary within a sequence so causal attention masks can block cross-document
    attention inside packed contexts.
    """
    buf_tokens: list[int] = []
    buf_docs: list[int] = []
    buf_sources: list[str] = []
    local_doc_id = 0

    for source_name, token_ids in doc_stream:
        if not token_ids:
            continue
        doc_with_eos = [*token_ids, eos_token_id]
        idx = 0
        n = len(doc_with_eos)
        while idx < n:
            space = seq_len - len(buf_tokens)
            take = min(space, n - idx)
            buf_tokens.extend(doc_with_eos[idx : idx + take])
            buf_docs.extend([local_doc_id] * take)
            if not buf_sources or buf_sources[-1] != source_name:
                buf_sources.append(source_name)
            idx += take

            if len(buf_tokens) == seq_len:
                yield PackedSequence(input_ids=buf_tokens, doc_ids=buf_docs, sources=buf_sources)
                buf_tokens = []
                buf_docs = []
                buf_sources = [source_name] if idx < n else []
                local_doc_id = 0
            elif idx == n:
                local_doc_id += 1


def _upload_file_with_retry(
    api: Any,
    *,
    path_or_fileobj: str,
    path_in_repo: str,
    repo_id: str,
    repo_type: str,
    commit_message: str,
    max_attempts: int = 6,
) -> None:
    """Upload a file to HF Hub with jittered exponential backoff for parallel matrix runs."""
    for attempt in range(1, max_attempts + 1):
        try:
            api.upload_file(
                path_or_fileobj=path_or_fileobj,
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type=repo_type,
                commit_message=commit_message,
            )
            return
        except Exception as exc:
            if attempt == max_attempts:
                raise
            delay = min(90.0, (2.0**attempt) * 2.5 + random.uniform(0.5, 4.0))
            print(
                f"[hf] Upload retry {attempt}/{max_attempts} for {path_in_repo} after {delay:.1f}s ({exc})",
                flush=True,
            )
            time.sleep(delay)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_parquet_shard(sequences: list[PackedSequence], out_path: Path) -> str:
    """Write packed sequences to a zstd-compressed Parquet shard and return its SHA-256."""
    table = pa.table(
        {
            "input_ids": pa.array([s.input_ids for s in sequences], type=pa.list_(pa.int32())),
            "doc_ids": pa.array([s.doc_ids for s in sequences], type=pa.list_(pa.int16())),
            "sources": pa.array([s.sources for s in sequences], type=pa.list_(pa.string())),
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out_path, compression="zstd")
    return _sha256_file(out_path)


def write_jsonl_zst_shard(sequences: list[PackedSequence], out_path: Path) -> str:
    """Write packed sequences as .jsonl.zst (native Levanter / streaming JSONL format)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cctx = zstd.ZstdCompressor(level=3)
    with out_path.open("wb") as raw_f, cctx.stream_writer(raw_f) as writer:
        for seq in sequences:
            line = json.dumps(
                {"input_ids": seq.input_ids, "doc_ids": seq.doc_ids, "sources": seq.sources},
                separators=(",", ":"),
            )
            writer.write((line + "\n").encode("utf-8"))
    return _sha256_file(out_path)


def write_text_jsonl_zst_shard(docs: list[dict[str, str]], out_path: Path) -> str:
    """Write vetted raw documents as {"text": ...} .jsonl.zst for Levanter LmDataConfig."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cctx = zstd.ZstdCompressor(level=3)
    with out_path.open("wb") as raw_f, cctx.stream_writer(raw_f) as writer:
        for doc in docs:
            writer.write((json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
    return _sha256_file(out_path)


def _extract_doc_license(meta: dict[str, Any], src: SourceSpec) -> str:
    return extract_provenance_metadata(meta, src)["license"]


def _write_manifest_doc_record(
    mf: Any,
    doc_seq: int,
    stage: str,
    src: SourceSpec,
    prov: dict[str, str],
    doc_tokens: int,
    doc_hash: str,
) -> None:
    record = {
        "doc_id": f"{stage}-{doc_seq:09d}",
        "source": src.name,
        "hf_id": src.hf_id,
        "upstream_source_id": prov["upstream_source_id"],
        "raw_license_evidence": prov["raw_license_evidence"],
        "license": prov["license"],
        "provenance_tier": prov["provenance_tier"],
        "filter_decision": "accepted",
        "transform_stage": stage,
        "token_count": doc_tokens,
        "text_sha256_16": doc_hash,
    }
    mf.write(json.dumps(record, ensure_ascii=False) + "\n")


def _iter_smoke_documents(sources: tuple[SourceSpec, ...], seed: int) -> Iterator[tuple[SourceSpec, str, dict[str, Any]]]:
    rng = random.Random(seed)
    weights = [s.weight for s in sources]
    for i in range(400):
        src = rng.choices(sources, weights=weights, k=1)[0]
        base = SMOKE_CORPUS[i % len(SMOKE_CORPUS)]
        text = (
            f"{base} "
            "Furthermore, careful experimental measurement and formal algorithmic verification ensure reproducibility. "
            f"(Sample {i} from {src.name})."
        )
        meta: dict[str, Any] = {
            "license": "CC-BY-4.0",
            "copyright_determination": "PUBLIC_USE_PERMITTED",
            "language": "Python" if src.bucket == "code" else "en",
            "categories": ["cs.LG", "math.OC"],
            "extfieldsofstudy": ["Physics", "Mathematics"],
            "dataset_id": f"smoke/{src.name}",
            "source": src.name,
        }
        yield src, text, meta


def _rss_mb() -> float:
    """Return current process peak/resident RSS in megabytes across Linux and macOS."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0


def _iter_hf_documents(
    sources: tuple[SourceSpec, ...],
    seed: int,
    token_counts: dict[str, int] | None = None,
    stage: str = "stage1",
    max_epochs: int = 3,
) -> Iterator[tuple[SourceSpec, str, dict[str, Any]]]:
    from unrealistic_alpha.config import extract_source_text, load_hf_source_stream

    iterators: list[list[Any]] = []
    for idx, src in enumerate(sources):
        ds = load_hf_source_stream(src, seed=seed + idx, buffer_size=32)
        iterators.append([src, iter(ds), idx, 1])
    print(f"[data_prep] Initialized {len(iterators)} streaming sources (stage={stage}, rss={_rss_mb():.0f}MB)")
    gc.collect()

    rng = random.Random(seed)
    weights = [(s.stage2_weight if stage == "stage2" and s.stage2_weight is not None else s.weight) for s, _, _, _ in iterators]

    while iterators:
        total = sum(token_counts.get(entry[0].name, 0) for entry in iterators) if token_counts is not None else 0
        if token_counts is None or total <= 0:
            chosen_idx = rng.choices(range(len(iterators)), weights=weights, k=1)[0]
        else:
            w_sum = sum(weights) or 1.0
            chosen_idx = max(
                range(len(iterators)),
                key=lambda i: (weights[i] / w_sum) * total - token_counts.get(iterators[i][0].name, 0),
            )
        src, it, src_idx, epoch = iterators[chosen_idx]
        try:
            row = next(it)
        except StopIteration:
            print(f"[data_prep] Source '{src.name}' finished epoch {epoch}/{max_epochs}")
            if epoch < max_epochs:
                next_epoch = epoch + 1
                reloaded = load_hf_source_stream(src, seed=seed + src_idx + next_epoch * 1009, buffer_size=32)
                iterators[chosen_idx][1] = iter(reloaded)
                iterators[chosen_idx][3] = next_epoch
                continue
            iterators.pop(chosen_idx)
            weights.pop(chosen_idx)
            gc.collect()
            continue
        yield src, extract_source_text(row, src), row


def _select_sources(stage: str, only_sources: list[str] | None) -> tuple[SourceSpec, ...]:
    if stage == "stage2":
        pool = tuple(s for s in STAGE1_SOURCES if s.annealing)
    else:
        pool = STAGE1_SOURCES

    if only_sources:
        allowed = set(only_sources)
        pool = tuple(s for s in pool if s.name in allowed)
        if not pool:
            raise ValueError(f"No matching sources found for --only-sources={only_sources}")
    return pool


def is_validation_holdout(text: str, holdout_mod: int = 200) -> bool:
    """Deterministically assign ~1/holdout_mod documents to held-out validation by content hash."""
    if holdout_mod <= 0:
        return False
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    return (int(digest, 16) % holdout_mod) == 0


def build_shards(
    tokenizer_path: Path,
    output_dir: Path,
    stage: str = "stage1",
    mode: str = "hf",
    seq_len: int = 2048,
    sequences_per_shard: int = 64_000,  # ~131M tokens/shard (~262 MB uint16)
    tokens_per_shard: int | None = None,
    max_shards: int = 10,
    target_tokens: int | None = None,
    shard_start: int = 0,
    seed: int = 42,
    shard_format: str = "parquet",
    output_type: str = "tokens",  # tokens | text (Levanter LmDataConfig JSONL)
    split_role: str = "all",  # all | train | val
    holdout_mod: int = 200,
    val_output_path: Path | None = None,
    val_max_docs: int = 2048,
    only_sources: list[str] | None = None,
    hub_subdir: str | None = None,
    push_to_hub: str | None = None,
    delete_after_upload: bool = False,
) -> list[Path]:
    """Stream, filter, tokenize, pack, and optionally push deterministic shards to HF Hub."""
    tok = Tokenizer.from_file(str(tokenizer_path))
    eos_id = tok.token_to_id("<|endoftext|>")
    if eos_id is None:
        raise ValueError(f"Tokenizer at {tokenizer_path} does not define <|endoftext|>.")

    sources = _select_sources(stage=stage, only_sources=only_sources)
    tracker = ProvenanceTracker(run_name=f"unrealistic-alpha-450m-{stage}")
    for src in sources:
        tracker.register_source(src.name, src.hf_id, src.declared_license, src.bucket)

    token_counts: dict[str, int] = {s.name: 0 for s in sources}
    raw_stream = (
        _iter_smoke_documents(sources, seed=seed)
        if mode == "smoke"
        else _iter_hf_documents(sources, seed=seed, token_counts=token_counts, stage=stage)
    )

    def vetted_token_stream() -> Iterator[tuple[str, list[int]]]:
        manifest_path = output_dir / "data_manifest.jsonl"
        doc_seq = 0
        with manifest_path.open("w", encoding="utf-8") as mf:
            for src, text, meta in raw_stream:
                ok, reason = passes_text_quality(text, quality_filter=src.quality_filter, metadata=meta)
                if not ok:
                    tracker.record_reject(src.name, reason)
                    continue
                is_val_doc = is_validation_holdout(text, holdout_mod=holdout_mod)
                if split_role == "train" and is_val_doc:
                    continue
                if split_role == "val" and not is_val_doc:
                    continue
                ids = tok.encode(text).ids
                if not ids:
                    tracker.record_reject(src.name, "empty_tokens")
                    continue
                doc_seq += 1
                doc_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
                prov = extract_provenance_metadata(meta, src)
                doc_tokens = len(ids) + 1
                _write_manifest_doc_record(mf, doc_seq, stage, src, prov, doc_tokens, doc_hash)
                token_counts[src.name] = token_counts.get(src.name, 0) + doc_tokens
                tracker.record_accept(src.name, token_count=doc_tokens, text_bytes=len(text.encode("utf-8")))
                yield src.name, ids

    api = None
    if push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.create_repo(repo_id=push_to_hub, repo_type="dataset", exist_ok=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    written_paths: list[Path] = []
    batch: list[PackedSequence] = []
    text_batch: list[dict[str, Any]] = []
    val_docs: list[dict[str, Any]] = []
    shard_idx = shard_start
    total_packed_tokens = 0
    repo_prefix = hub_subdir or stage

    if output_type == "text":
        manifest_path = output_dir / "data_manifest.jsonl"
        doc_seq = 0
        shard_tokens = 0
        next_log_tokens = 25_000_000

        def _flush_text_batch() -> None:
            nonlocal text_batch, shard_idx, shard_tokens, next_log_tokens
            shard_name = f"{stage}_shard_{shard_idx:05d}.jsonl.zst"
            out_path = output_dir / shard_name
            num_docs = len(text_batch)
            flushed_tokens = shard_tokens
            digest = write_text_jsonl_zst_shard(text_batch, out_path)
            tracker.record_shard(shard_name, num_sequences=num_docs, num_tokens=flushed_tokens, sha256=digest)
            if api and push_to_hub:
                _upload_file_with_retry(
                    api,
                    path_or_fileobj=str(out_path),
                    path_in_repo=f"{repo_prefix}/{shard_name}",
                    repo_id=push_to_hub,
                    repo_type="dataset",
                    commit_message=f"Add {repo_prefix}/{shard_name}",
                )
                if delete_after_upload and out_path.exists():
                    out_path.unlink()
            written_paths.append(out_path)
            text_batch = []
            shard_tokens = 0
            next_log_tokens = 25_000_000
            shard_idx += 1
            gc.collect()
            print(
                f"[data_prep] Flushed {shard_name}: {num_docs:,} docs, "
                f"{flushed_tokens:,} tokens (total={total_packed_tokens:,}, rss={_rss_mb():.0f}MB)"
            )

        def _process_pending_docs(pending: list[tuple[SourceSpec, str, dict[str, Any]]], mf: Any) -> bool:
            nonlocal doc_seq, total_packed_tokens, shard_tokens, next_log_tokens
            if not pending:
                return False
            encodings = tok.encode_batch([item[1] for item in pending])
            for (p_src, p_text, p_meta), enc in zip(pending, encodings):
                ids = enc.ids
                if not ids:
                    tracker.record_reject(p_src.name, "empty_tokens")
                    continue
                doc_tokens = len(ids) + 1
                doc_seq += 1
                prov = extract_provenance_metadata(p_meta, p_src)
                doc_lic = prov["license"]
                doc_hash = hashlib.sha256(p_text.encode("utf-8")).hexdigest()[:16]
                _write_manifest_doc_record(mf, doc_seq, stage, p_src, prov, doc_tokens, doc_hash)
                tracker.record_accept(p_src.name, token_count=doc_tokens, text_bytes=len(p_text.encode("utf-8")))
                token_counts[p_src.name] = token_counts.get(p_src.name, 0) + doc_tokens
                text_batch.append({"text": p_text, "source": p_src.name, "license": doc_lic})
                total_packed_tokens += doc_tokens
                shard_tokens += doc_tokens
                if shard_tokens >= next_log_tokens:
                    target_str = f"{tokens_per_shard:,}" if tokens_per_shard else str(sequences_per_shard)
                    print(
                        f"[data_prep] Progress shard_{shard_idx:05d}: {shard_tokens:,}/{target_str} tokens "
                        f"({doc_seq:,} docs, rss={_rss_mb():.0f}MB)"
                    )
                    next_log_tokens += 25_000_000
                shard_full = (
                    shard_tokens >= tokens_per_shard
                    if tokens_per_shard is not None
                    else len(text_batch) >= sequences_per_shard
                )
                if shard_full or (target_tokens and total_packed_tokens >= target_tokens):
                    _flush_text_batch()
                    if (shard_idx - shard_start >= max_shards) or (target_tokens and total_packed_tokens >= target_tokens):
                        return True
            return False

        pending_docs: list[tuple[SourceSpec, str, dict[str, Any]]] = []
        stop_early = False
        with manifest_path.open("w", encoding="utf-8") as mf:
            for src, text, meta in raw_stream:
                ok, reason = passes_text_quality(text, quality_filter=src.quality_filter, metadata=meta)
                if not ok:
                    tracker.record_reject(src.name, reason)
                    continue
                is_val_doc = is_validation_holdout(text, holdout_mod=holdout_mod)
                if split_role == "train" and is_val_doc:
                    if val_output_path is not None and len(val_docs) < val_max_docs:
                        doc_lic = _extract_doc_license(meta, src)
                        val_docs.append({"text": text, "source": src.name, "license": doc_lic})
                    continue
                if split_role == "val" and not is_val_doc:
                    continue
                pending_docs.append((src, text, meta))
                if len(pending_docs) >= 64:
                    stop_early = _process_pending_docs(pending_docs, mf)
                    pending_docs.clear()
                    if stop_early:
                        break
            if not stop_early and pending_docs:
                _process_pending_docs(pending_docs, mf)
                pending_docs.clear()
        if text_batch and (shard_idx - shard_start) < max_shards and (not target_tokens or total_packed_tokens < target_tokens):
            _flush_text_batch()
        if val_output_path is not None and val_docs:
            write_text_jsonl_zst_shard(val_docs, val_output_path)
            if api and push_to_hub:
                _upload_file_with_retry(
                    api,
                    path_or_fileobj=str(val_output_path),
                    path_in_repo=f"{repo_prefix}/{val_output_path.name}",
                    repo_id=push_to_hub,
                    repo_type="dataset",
                    commit_message=f"Add disjoint {repo_prefix}/{val_output_path.name}",
                )
                if delete_after_upload and val_output_path.exists():
                    val_output_path.unlink()
    else:
        for packed in pack_documents_into_sequences(vetted_token_stream(), seq_len=seq_len, eos_token_id=eos_id):
            batch.append(packed)
            if len(batch) >= sequences_per_shard:
                shard_path = _flush_shard(
                    batch=batch,
                    output_dir=output_dir,
                    stage=stage,
                    repo_prefix=repo_prefix,
                    shard_idx=shard_idx,
                    shard_format=shard_format,
                    seq_len=seq_len,
                    tracker=tracker,
                    api=api,
                    push_to_hub=push_to_hub,
                    delete_after_upload=delete_after_upload,
                )
                written_paths.append(shard_path)
                total_packed_tokens += len(batch) * seq_len
                batch = []
                shard_idx += 1
                if (shard_idx - shard_start >= max_shards) or (target_tokens and total_packed_tokens >= target_tokens):
                    break

        if batch and (shard_idx - shard_start) < max_shards and (not target_tokens or total_packed_tokens < target_tokens):
            shard_path = _flush_shard(
                batch=batch,
                output_dir=output_dir,
                stage=stage,
                repo_prefix=repo_prefix,
                shard_idx=shard_idx,
                shard_format=shard_format,
                seq_len=seq_len,
                tracker=tracker,
                api=api,
                push_to_hub=push_to_hub,
                delete_after_upload=delete_after_upload,
            )
            written_paths.append(shard_path)

    manifest_path, card_path = tracker.save(output_dir)
    doc_manifest_path = output_dir / "data_manifest.jsonl"
    if api and push_to_hub:
        for meta_file in (manifest_path, card_path, doc_manifest_path):
            if not meta_file.exists():
                continue
            remote_name = (
                f"{repo_prefix}/manifests/batch_{shard_start:05d}_{meta_file.name}"
                if shard_start > 0
                else f"{repo_prefix}/{meta_file.name}"
            )
            _upload_file_with_retry(
                api,
                path_or_fileobj=str(meta_file),
                path_in_repo=remote_name,
                repo_id=push_to_hub,
                repo_type="dataset",
                commit_message=f"Update {repo_prefix} provenance metadata (shard_start={shard_start})",
            )
    return written_paths


def _flush_shard(
    batch: list[PackedSequence],
    output_dir: Path,
    stage: str,
    repo_prefix: str,
    shard_idx: int,
    shard_format: str,
    seq_len: int,
    tracker: ProvenanceTracker,
    api: Any,
    push_to_hub: str | None,
    delete_after_upload: bool,
) -> Path:
    ext = "parquet" if shard_format == "parquet" else "jsonl.zst"
    shard_name = f"{stage}_shard_{shard_idx:05d}.{ext}"
    out_path = output_dir / shard_name

    if shard_format == "parquet":
        digest = write_parquet_shard(batch, out_path)
    else:
        digest = write_jsonl_zst_shard(batch, out_path)

    tracker.record_shard(shard_name, num_sequences=len(batch), num_tokens=len(batch) * seq_len, sha256=digest)

    if api and push_to_hub:
        _upload_file_with_retry(
            api,
            path_or_fileobj=str(out_path),
            path_in_repo=f"{repo_prefix}/{shard_name}",
            repo_id=push_to_hub,
            repo_type="dataset",
            commit_message=f"Add {repo_prefix}/{shard_name}",
        )
        if delete_after_upload and out_path.exists():
            out_path.unlink()

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic Kaggle CPU shard packer for Unrealistic-Alpha.")
    parser.add_argument("--tokenizer", type=Path, default=Path("artifacts/tokenizer/tokenizer.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/shards"))
    parser.add_argument("--stage", choices=["stage1", "stage2"], default="stage1")
    parser.add_argument("--mode", choices=["smoke", "hf"], default="hf")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--sequences-per-shard", type=int, default=64_000)
    parser.add_argument("--tokens-per-shard", type=int, default=None, help="Token budget per shard in --output-type text mode.")
    parser.add_argument("--max-shards", type=int, default=16)
    parser.add_argument("--target-tokens", type=int, default=None, help="Optional token cap (e.g. 1000000000 for 1B MVP).")
    parser.add_argument("--shard-start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--format", dest="shard_format", choices=["parquet", "jsonl.zst"], default="parquet")
    parser.add_argument("--output-type", choices=["tokens", "text"], default="tokens", help="'text' writes Levanter-ready {\"text\": ...} JSONL.")
    parser.add_argument("--split-role", choices=["all", "train", "val"], default="all", help="Hash-based disjoint train/val split.")
    parser.add_argument("--holdout-mod", type=int, default=200, help="Deterministic 1/N validation holdout modulus.")
    parser.add_argument("--val-output", type=Path, default=None, help="Optional sidecar validation .jsonl.zst path written during --split-role train.")
    parser.add_argument("--val-max-docs", type=int, default=2048)
    parser.add_argument("--only-sources", nargs="+", default=None, help="Run specific source(s) for parallel CPU jobs.")
    parser.add_argument("--hub-subdir", type=str, default=None, help="Optional HF dataset subfolder (e.g. code_py).")
    parser.add_argument("--push-to-hub", type=str, default=None, help="Target HF dataset repo ID.")
    parser.add_argument("--delete-after-upload", action="store_true", help="Delete local shard after HF upload.")
    args = parser.parse_args()

    shards = build_shards(
        tokenizer_path=args.tokenizer,
        output_dir=args.output_dir,
        stage=args.stage,
        mode=args.mode,
        seq_len=args.seq_len,
        sequences_per_shard=args.sequences_per_shard,
        tokens_per_shard=args.tokens_per_shard,
        max_shards=args.max_shards,
        target_tokens=args.target_tokens,
        shard_start=args.shard_start,
        seed=args.seed,
        shard_format=args.shard_format,
        output_type=args.output_type,
        split_role=args.split_role,
        holdout_mod=args.holdout_mod,
        val_output_path=args.val_output,
        val_max_docs=args.val_max_docs,
        only_sources=args.only_sources,
        hub_subdir=args.hub_subdir,
        push_to_hub=args.push_to_hub,
        delete_after_upload=args.delete_after_upload,
    )
    print(f"Prepared {len(shards)} shards in {args.output_dir}")


if __name__ == "__main__":
    main()
