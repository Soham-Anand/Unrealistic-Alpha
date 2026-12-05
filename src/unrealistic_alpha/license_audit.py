"""Standalone license audit, per-document manifest verification, and release_checksums.txt builder."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from unrealistic_alpha.provenance import is_excluded_source, is_permissive_license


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
    parser = argparse.ArgumentParser(description="Audit data_manifest.jsonl licenses & build release_checksums.txt.")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to data_manifest.jsonl")
    parser.add_argument("--checksum-dir", type=Path, default=None, help="Optional directory to checksum.")
    args = parser.parse_args()

    report = audit_data_manifest(args.manifest)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)

    if args.checksum_dir:
        out = write_release_checksums(args.checksum_dir)
        print(f"Wrote checksums -> {out}")


if __name__ == "__main__":
    main()
