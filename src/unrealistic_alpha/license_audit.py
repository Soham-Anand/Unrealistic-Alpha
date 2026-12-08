"""Standalone license audit, per-document manifest verification, and release_checksums.txt builder."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

from unrealistic_alpha.provenance import is_excluded_source, is_permissive_license

_DUAL_LICENSE_OPT_IN_SOURCES: frozenset[str] = frozenset(
    {"stackv2_edu_filtered", "stackv2_broad", "stackv2_html_filtered", "proof_pile_2"}
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_data_manifest(manifest_path: Path) -> dict[str, Any]:
    """Audit every document record in data_manifest.jsonl for strict permissive provenance."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    total_docs = 0
    total_tokens = 0
    violations: list[dict[str, Any]] = []
    license_counts: dict[str, int] = {}

    with manifest_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            total_docs += 1
            total_tokens += int(record.get("token_count", 0))

            lic = record.get("license")
            source = record.get("source")
            if is_excluded_source(str(source or "")):
                violations.append({"line": line_no, "doc_id": record.get("doc_id"), "reason": f"excluded_source:{source}"})
                continue
            require_all = bool(record.get("provenance_tier")) or source == "dpi_non_sa"
            if not is_permissive_license(lic, require_all=require_all):
                violations.append({"line": line_no, "doc_id": record.get("doc_id"), "reason": f"invalid_license:{lic}"})
                continue

            key = ",".join(lic) if isinstance(lic, list) else str(lic)
            license_counts[key] = license_counts.get(key, 0) + 1

    return {
        "manifest": str(manifest_path),
        "total_docs": total_docs,
        "total_tokens": total_tokens,
        "passed": len(violations) == 0,
        "violation_count": len(violations),
        "violations": violations[:25],
        "license_counts": license_counts,
    }


def audit_shard_record(record: dict[str, Any], shard_name: str, line_no: int) -> tuple[bool, str]:
    """Validate a single packed shard JSON record for non-empty text and permissive provenance."""
    text = record.get("text")
    if not isinstance(text, str) or not text.strip():
        return False, "empty_text"
    source = str(record.get("source") or "")
    if is_excluded_source(source):
        return False, f"excluded_source:{source}"
    lic = record.get("license")
    require_all = source not in _DUAL_LICENSE_OPT_IN_SOURCES
    if not is_permissive_license(lic, require_all=require_all):
        return False, f"invalid_license:{lic}"
    return True, "ok"


def audit_hf_dataset(
    repo_id: str,
    worker_index: int = 0,
    num_workers: int = 1,
    stages: tuple[str, ...] = ("stage1", "stage2"),
    api: Any | None = None,
    fs: Any | None = None,
) -> dict[str, Any]:
    """Stream packed .jsonl.zst shards and manifests from HF Hub and audit every document."""
    import zstandard as zstd
    from huggingface_hub import HfApi, HfFileSystem

    token = os.environ.get("HF_TOKEN")
    api = api or HfApi(token=token)
    fs = fs or HfFileSystem(token=token)

    shard_files: list[str] = []
    manifest_files: list[str] = []
    for stage in stages:
        for entry in api.list_repo_tree(repo_id, path_in_repo=stage, recursive=True, repo_type="dataset"):
            rel = getattr(entry, "rfilename", None) or getattr(entry, "path", "")
            rel_str = str(rel)
            if rel_str.endswith(".jsonl.zst"):
                shard_files.append(rel_str)
            elif rel_str.endswith("data_manifest.jsonl"):
                manifest_files.append(rel_str)

    shard_files = sorted(shard_files)
    manifest_files = sorted(manifest_files)
    my_shards = [p for idx, p in enumerate(shard_files) if idx % num_workers == worker_index]
    my_manifests = manifest_files if worker_index == 0 else []

    total_docs = 0
    total_chars = 0
    shards_checked = 0
    manifests_checked = 0
    manifest_docs = 0
    license_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    violations: list[dict[str, Any]] = []

    for rel_path in my_shards:
        uri = f"datasets/{repo_id}/{rel_path}"
        shard_docs = 0
        for attempt in range(3):
            try:
                shard_docs = 0
                with fs.open(uri, "rb") as raw_f, io.BufferedReader(
                    raw_f, buffer_size=512 * 1024
                ) as buf_f, zstd.ZstdDecompressor().stream_reader(buf_f) as reader:
                    for line_no, raw_line in enumerate(io.TextIOWrapper(reader, encoding="utf-8", errors="replace"), start=1):
                        line = raw_line.strip()
                        if not line:
                            continue
                        record = json.loads(line)
                        shard_docs += 1
                        total_docs += 1
                        ok, reason = audit_shard_record(record, rel_path, line_no)
                        if not ok:
                            if len(violations) < 50:
                                violations.append({"file": rel_path, "line": line_no, "source": record.get("source"), "reason": reason})
                            continue
                        total_chars += len(record["text"])
                        lic = record.get("license")
                        lic_key = ",".join(lic) if isinstance(lic, list) else str(lic)
                        license_counts[lic_key] += 1
                        source_counts[str(record.get("source") or "unknown")] += 1
                break
            except (OSError, TimeoutError, EOFError, zstd.ZstdError) as exc:
                if attempt == 2:
                    violations.append({"file": rel_path, "line": 0, "reason": f"stream_error:{exc}"})
                else:
                    time.sleep(2.0 * (attempt + 1))
        if shard_docs == 0:
            violations.append({"file": rel_path, "line": 0, "reason": "empty_shard"})
        shards_checked += 1
        print(f"[audit] Checked {rel_path}: {shard_docs:,} docs (worker {worker_index} total={total_docs:,}, violations={len(violations)})")

    for rel_path in my_manifests:
        uri = f"datasets/{repo_id}/{rel_path}"
        with fs.open(uri, "rb") as raw_f, io.BufferedReader(raw_f, buffer_size=256 * 1024) as buf_f:
            for line_no, raw_line in enumerate(io.TextIOWrapper(buf_f, encoding="utf-8", errors="replace"), start=1):
                line = raw_line.strip()
                if not line:
                    continue
                record = json.loads(line)
                manifest_docs += 1
                lic = record.get("license")
                source = str(record.get("source") or "")
                if is_excluded_source(source) or not is_permissive_license(lic, require_all=(source not in _DUAL_LICENSE_OPT_IN_SOURCES)):
                    if len(violations) < 50:
                        violations.append({"file": rel_path, "line": line_no, "doc_id": record.get("doc_id"), "reason": f"manifest_violation:{source}:{lic}"})
        manifests_checked += 1

    return {
        "repo_id": repo_id,
        "worker_index": worker_index,
        "num_workers": num_workers,
        "shards_checked": shards_checked,
        "manifests_checked": manifests_checked,
        "manifest_docs": manifest_docs,
        "total_docs": total_docs,
        "total_chars": total_chars,
        "passed": len(violations) == 0 and shards_checked == len(my_shards),
        "violation_count": len(violations),
        "violations": violations,
        "license_counts": dict(license_counts),
        "source_counts": dict(source_counts),
    }


def write_release_checksums(target_dir: Path, output_file: Path | None = None) -> Path:
    """Generate SHA256SUMS-style release_checksums.txt for all release files under target_dir."""
    out = output_file or (target_dir / "release_checksums.txt")
    entries: list[str] = []
    for path in sorted(target_dir.rglob("*")):
        if not path.is_file() or path.resolve() == out.resolve():
            continue
        rel = path.relative_to(target_dir).as_posix()
        entries.append(f"{sha256_file(path)}  {rel}")
    out.write_text("\n".join(entries) + ("\n" if entries else ""), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit data_manifest.jsonl or HF dataset shards & build release_checksums.txt.")
    parser.add_argument("--manifest", type=Path, default=None, help="Path to local data_manifest.jsonl")
    parser.add_argument("--hf-repo", type=str, default=None, help="HF dataset repo ID to stream-audit (e.g. DoctorJhatka/unrealistic-alpha-60b).")
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON report output path.")
    parser.add_argument("--checksum-dir", type=Path, default=None, help="Optional directory to checksum.")
    args = parser.parse_args()

    if not args.manifest and not args.hf_repo:
        parser.error("Provide either --manifest or --hf-repo")

    if args.hf_repo:
        report = audit_hf_dataset(
            repo_id=args.hf_repo,
            worker_index=args.worker_index,
            num_workers=args.num_workers,
        )
    else:
        report = audit_data_manifest(args.manifest)

    payload = json.dumps(report, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    if not report["passed"]:
        raise SystemExit(1)

    if args.checksum_dir:
        out = write_release_checksums(args.checksum_dir)
        print(f"Wrote checksums -> {out}")


if __name__ == "__main__":
    main()
