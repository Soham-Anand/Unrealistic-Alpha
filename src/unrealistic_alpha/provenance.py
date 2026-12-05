"""Strict CC0 / CC-BY / permissive provenance filtering and Data Provenance Card generation."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from unrealistic_alpha.config import (
    EXCLUDED_ARXIV_PREFIXES,
    PES2O_SPARSE_BIO_FIELDS,
    PES2O_TARGET_FIELDS,
    TARGET_ARXIV_PREFIXES,
    TARGET_CODE_LANGUAGES,
)

# Strictly permissive licenses allowed by the Open-Science 450M blueprint.
# Explicitly excludes copyleft (GPL/AGPL/CC-BY-SA), non-commercial (NC), and unverified licenses.
ALLOWED_LICENSES: frozenset[str] = frozenset(
    {
        "cc0",
        "cc0-1.0",
        "cc-by",
        "cc-by-3.0",
        "cc-by-4.0",
        "odc-by",
        "mit",
        "mit-0",
        "apache-2.0",
        "bsd-2-clause",
        "bsd-3-clause",
        "bsd",
        "isc",
        "unlicense",
        "public-domain",
        "nasa-public-use",
    }
)

EXCLUDED_SOURCE_SUBSTRINGS: tuple[str, ...] = (
    "pre-1928",
    "pre_1928",
    "raw_govt",
    "gov_filing",
    "sec_edgar",
    "unverified_web",
    "commoncrawl",
    "c4_raw",
    "oscar_raw",
)

_SENTENCE_PUNCT_RE = re.compile(r"[.!?]")
_WORD_RE = re.compile(r"\b\w+\b")


ALLOWED_NASA_DETERMINATIONS: frozenset[str] = frozenset(
    {
        "GOV_PUBLIC_USE_PERMITTED",
        "PUBLIC_USE_PERMITTED",
        "GOV_PERMITTED",
    }
)
PES2O_BIO_CAP_MODULUS = 5  # Retain ~20% of non-clinical Biology-only papers for Bio basics without bloat

_RESTRICTED_LICENSE_TOKENS: tuple[str, ...] = (
    "by-nc",
    "by-sa",
    "by-nd",
    "noncommercial",
    "non-commercial",
    "sharealike",
    "share-alike",
    "nodir",
    "no-deriv",
    "noderiv",
    "gpl",
    "agpl",
    "lgpl",
)

def normalize_license(raw: str) -> str:
    """Normalize SPDX, URL, and human-readable license strings to canonical keys."""
    cleaned = raw.strip().lower().replace("_", "-").replace(" ", "-")
    aliases = {
        "ccby": "cc-by",
        "cc-by-4": "cc-by-4.0",
        "cc-by-3": "cc-by-3.0",
        "cc0-universal": "cc0-1.0",
        "publicdomain": "public-domain",
        "apache2": "apache-2.0",
        "apache-2": "apache-2.0",
        "apache-2-license": "apache-2.0",
        "mit-license": "mit",
        "bsd-3": "bsd-3-clause",
        "bsd-2": "bsd-2-clause",
        "gov-public-use-permitted": "nasa-public-use",
        "public-use-permitted": "nasa-public-use",
        "gov-permitted": "nasa-public-use",
    }
    if cleaned in aliases:
        return aliases[cleaned]

    # Never coerce non-commercial, share-alike, no-derivatives, or copyleft strings.
    if any(tok in cleaned for tok in _RESTRICTED_LICENSE_TOKENS):
        return cleaned

    if "apache.org/licenses/license-2.0" in cleaned or "apache-2-license" in cleaned:
        return "apache-2.0"
    if "mit-license" in cleaned or cleaned == "mit":
        return "mit"
    if "creativecommons.org/licenses/by/" in cleaned or "creative-commons---attribution" in cleaned:
        if "4.0" in cleaned:
            return "cc-by-4.0"
        if "3.0" in cleaned:
            return "cc-by-3.0"
        return "cc-by"
    if "creativecommons.org/publicdomain/zero/" in cleaned or "public-domain---cc0" in cleaned:
        return "cc0-1.0"
    if "publicdomain" in cleaned or "public-domain" in cleaned:
        return "public-domain"
    return cleaned


def is_permissive_license(
    license_value: str | list[str] | tuple[str, ...] | None,
    require_all: bool = False,
) -> bool:
    """Validate declared license(s) against ALLOWED_LICENSES.

    When ``require_all=True``, mixed multi-license collections (e.g. DPI subsets bundling
    Apache-2.0 with CC-BY-SA) are rejected if any element is non-permissive or restricted.
    """
    if license_value is None:
        return False

    raw_items = [license_value] if isinstance(license_value, str) else list(license_value)
    candidates: list[str] = []
    for item in raw_items:
        if isinstance(item, str):
            if "://" in item:
                # Preserve URLs (e.g. https://creativecommons.org/licenses/by-sa/4.0/) intact.
                candidates.extend(re.split(r"[,;]+", item))
            else:
                candidates.extend(re.split(r"[,;/]+", item))
    normalized = [normalize_license(item) for item in candidates if item.strip()]
    if not normalized:
        return False

    if require_all:
        return all(lic in ALLOWED_LICENSES for lic in normalized)
    return any(lic in ALLOWED_LICENSES for lic in normalized)


def is_excluded_source(source_tag: str | None) -> bool:
    """Reject explicitly excluded provenance categories (pre-1928 books, raw govt filings, raw web scrapes)."""
    if not source_tag:
        return False
    lowered = source_tag.strip().lower()
    return any(pattern in lowered for pattern in EXCLUDED_SOURCE_SUBSTRINGS)


def passes_youtube_commons_quality(text: str, min_chars: int = 200) -> tuple[bool, str]:
    """Filter YouTube-Commons CC-BY transcripts for punctuation, casing, and non-repetitive coherence."""
    stripped = text.strip()
    if len(stripped) < min_chars:
        return False, "too_short"

    punct_count = len(_SENTENCE_PUNCT_RE.findall(stripped))
    expected_min_punct = max(2, len(stripped) // 400)
    if punct_count < expected_min_punct:
        return False, "low_punctuation"

    has_upper = any(c.isupper() for c in stripped)
    has_lower = any(c.islower() for c in stripped)
    if not (has_upper and has_lower):
        return False, "missing_mixed_case"

    words = _WORD_RE.findall(stripped.lower())
    if len(words) < 35:
        return False, "too_few_words"
    unique_ratio = len(set(words)) / len(words)
    if unique_ratio < 0.25:
        return False, "excessive_repetition"

    return True, "ok"


def _extract_nested_metadata(row: dict[str, Any]) -> dict[str, Any]:
    nested = row.get("metadata")
    if isinstance(nested, dict):
        merged = dict(nested)
        for key in (
            "license",
            "licenses",
            "detected_licenses",
            "license_url",
            "copyright_determination",
            "language",
            "categories",
            "source",
            "dataset_id",
            "provenance",
            "url",
            "book_title",
            "chapter_title",
            "max_stars_repo_name",
        ):
            if key in row and key not in merged:
                merged[key] = row[key]
        return merged
    return row


def _has_restricted_license_text(value: Any) -> bool:
    """Return True if raw license or URL value contains SA, NC, ND, or GPL/AGPL/LGPL markers."""
    if value is None:
        return False
    items = [value] if isinstance(value, str) else list(value) if isinstance(value, (list, tuple, set)) else [str(value)]
    for item in items:
        lowered = str(item).strip().lower().replace("_", "-")
        if any(tok in lowered for tok in _RESTRICTED_LICENSE_TOKENS):
            return True
    return False


def _extract_lang_tokens(meta: dict[str, Any]) -> list[str]:
    raw = meta.get("language") or meta.get("lang")
    if raw is None:
        return []
    if isinstance(raw, (list, tuple, set)):
        return [str(x).strip().lower() for x in raw if str(x).strip()]
    return [str(raw).strip().lower()] if str(raw).strip() else []


def _looks_english_latin(text: str, meta: dict[str, Any]) -> bool:
    """Reject explicitly non-English docs and heavy non-Latin scripts (multilingual out of v1 scope)."""
    langs = _extract_lang_tokens(meta)
    en_tags = {"en", "eng", "en-us", "en-gb", "english"}
    code_langs = {c.lower() for c in TARGET_CODE_LANGUAGES}
    if langs and not any(lg in en_tags or lg in code_langs for lg in langs):
        return False
    sample = text.strip()[:1000]
    if not sample:
        return False
    latin_count = sum(1 for ch in sample if ord(ch) < 0x0250 or ch in "\u2013\u2014\u2018\u2019\u201c\u201d\u2022")
    return (latin_count / len(sample)) >= 0.80


def extract_provenance_metadata(meta: dict[str, Any], src: Any) -> dict[str, str]:
    """Extract normalized license, raw license evidence, upstream source ID, and tier for manifest ledger."""
    nested = _extract_nested_metadata(meta)
    if getattr(src, "quality_filter", "") == "nasa_ntrs" and nested.get("copyright_determination"):
        raw_lic = nested.get("copyright_determination")
    else:
        raw_lic = (
            nested.get("license")
            or nested.get("detected_licenses")
            or nested.get("licenses")
            or nested.get("oa_license")
            or nested.get("copyright_determination")
            or getattr(src, "declared_license", "unknown")
        )
    if isinstance(raw_lic, (list, tuple, set)):
        raw_items = [str(x).strip() for x in raw_lic if str(x).strip()]
        raw_evidence = ", ".join(raw_items) if raw_items else str(getattr(src, "declared_license", "unknown"))
        norm_items = list(dict.fromkeys(normalize_license(x) for x in raw_items))
        norm_lic = ", ".join(norm_items) if norm_items else str(getattr(src, "declared_license", "unknown"))
    else:
        raw_evidence = str(raw_lic).strip()
        # Preserve multi-value declared_license summaries while normalizing URLs and NASA determinations cleanly.
        if "://" in raw_evidence or raw_evidence.upper() in ALLOWED_NASA_DETERMINATIONS:
            norm_lic = normalize_license(raw_evidence)
        else:
            norm_lic = raw_evidence

    upstream_parts = [
        nested.get("dataset_id"),
        nested.get("max_stars_repo_name"),
        nested.get("book_title"),
        nested.get("provenance"),
        nested.get("url"),
        nested.get("id"),
    ]
    upstream = next((str(p).strip() for p in upstream_parts if p is not None and str(p).strip()), str(getattr(src, "hf_id", "")))
    return {
        "license": norm_lic,
        "raw_license_evidence": raw_evidence[:300],
        "upstream_source_id": upstream[:300],
        "provenance_tier": str(getattr(src, "provenance_tier", "tier2_attribution")),
    }


def passes_text_quality(
    text: str | None,
    quality_filter: str = "standard",
    metadata: dict[str, Any] | None = None,
    min_chars: int = 120,
) -> tuple[bool, str]:
    """Unified provenance + quality gate for every incoming document."""
    if not isinstance(text, str) or not text.strip():
        return False, "empty_text"

    meta = _extract_nested_metadata(metadata or {})
    source_tag = str(meta.get("source") or meta.get("subset") or meta.get("collection") or "")
    if is_excluded_source(source_tag):
        return False, "excluded_source_category"

    if quality_filter not in {"stackv2_edu", "proof_pile"} and not _looks_english_latin(text, meta):
        return False, "non_english_content"

    if quality_filter == "stackv2_edu":
        lic = meta.get("license") or meta.get("detected_licenses") or meta.get("licenses")
        if not is_permissive_license(lic):
            return False, "non_permissive_code_license"
        if meta.get("is_generated") is True or meta.get("is_vendor") is True:
            return False, "generated_or_vendor_code"
        lang = meta.get("language")
        if lang and str(lang) not in TARGET_CODE_LANGUAGES:
            return False, "excluded_code_language"
        if len(text) < 64 or len(text) > 500_000:
            return False, "code_length_out_of_bounds"
        return True, "ok"

    if quality_filter == "common_pile_arxiv":
        lic = meta.get("license")
        if lic is not None and (not is_permissive_license(lic, require_all=True) or _has_restricted_license_text(lic)):
            return False, "non_permissive_arxiv_license"
        cats = meta.get("categories")
        if cats:
            cat_str = " ".join(cats) if isinstance(cats, list) else str(cats)
            if any(excl in cat_str for excl in EXCLUDED_ARXIV_PREFIXES) and not any(
                prefix in cat_str for prefix in TARGET_ARXIV_PREFIXES
            ):
                return False, "excluded_biology_arxiv_category"
            if not any(prefix in cat_str for prefix in TARGET_ARXIV_PREFIXES):
                return False, "non_stem_arxiv_category"
        if len(text.strip()) < min_chars:
            return False, "too_short"
        return True, "ok"

    if quality_filter in {"pes2o_stem", "pes2o_stem_bio_capped"}:
        lic = meta.get("license") or meta.get("oa_license")
        if lic is not None and (not is_permissive_license(lic, require_all=True) or _has_restricted_license_text(lic)):
            return False, "non_permissive_license"
        fields = meta.get("extfieldsofstudy")
        if isinstance(fields, list) and fields:
            field_set = {str(f) for f in fields}
            has_stem = bool(field_set & PES2O_TARGET_FIELDS)
            has_sparse = bool(field_set & PES2O_SPARSE_BIO_FIELDS)
            if has_sparse and not has_stem:
                if quality_filter == "pes2o_stem" or ("Biology" not in field_set):
                    return False, "excluded_biology_medicine_pes2o"
                # Allow foundational Biology-only papers at a deterministic <=20% sample rate.
                bio_hash = int(hashlib.sha256(text[:512].encode("utf-8")).hexdigest()[:8], 16)
                if bio_hash % PES2O_BIO_CAP_MODULUS != 0:
                    return False, "capped_biology_pes2o"
            elif not has_stem:
                return False, "non_physical_stem_pes2o"
        if len(text.strip()) < min_chars:
            return False, "too_short"
        return True, "ok"

    if quality_filter == "nasa_ntrs":
        det = str(meta.get("copyright_determination") or "").strip().upper()
        if det not in ALLOWED_NASA_DETERMINATIONS:
            return False, "non_permissive_nasa_determination"
        if len(text.strip()) < min_chars:
            return False, "too_short"
        return True, "ok"

    if quality_filter == "dpi_non_sa":
        lic = meta.get("license") or meta.get("licenses")
        lic_url = meta.get("license_url")
        if _has_restricted_license_text(lic) or _has_restricted_license_text(lic_url):
            return False, "non_permissive_mixed_dpi_license"
        if not is_permissive_license(lic, require_all=True):
            return False, "non_permissive_mixed_dpi_license"
        if len(text.strip()) < min_chars:
            return False, "too_short"
        return True, "ok"

    if quality_filter == "openstax_en":
        langs = _extract_lang_tokens(meta)
        if langs and not any(lg in {"en", "eng", "english"} for lg in langs):
            return False, "non_english_openstax"
        lic = meta.get("license")
        if lic is not None and (not is_permissive_license(lic, require_all=True) or _has_restricted_license_text(lic)):
            return False, "non_permissive_license"
        if len(text.strip()) < min_chars:
            return False, "too_short"
        return True, "ok"

    if quality_filter == "proof_pile":
        lic = meta.get("license") or meta.get("detected_licenses")
        if lic is not None and (not is_permissive_license(lic, require_all=True) or _has_restricted_license_text(lic)):
            return False, "non_permissive_code_license"
        if len(text.strip()) < 64:
            return False, "too_short"
        return True, "ok"

    if quality_filter == "youtube_commons":
        lic = meta.get("license") or meta.get("oa_license")
        if lic is not None and (not is_permissive_license(lic, require_all=True) or _has_restricted_license_text(lic)):
            return False, "non_permissive_license"
        return passes_youtube_commons_quality(text, min_chars=max(min_chars, 200))

    std_lic = meta.get("license") if meta.get("license") is not None else meta.get("oa_license")
    if std_lic is not None:
        if not is_permissive_license(std_lic, require_all=True) or _has_restricted_license_text(std_lic):
            return False, "non_permissive_license"

    if len(text.strip()) < min_chars:
        return False, "too_short"
    return True, "ok"


@dataclass
class SourceStats:
    """Per-source acceptance, rejection, and token telemetry."""

    declared_license: str
    bucket: str
    hf_id: str
    accepted_docs: int = 0
    rejected_docs: int = 0
    tokens: int = 0
    utf8_bytes: int = 0
    rejection_reasons: Counter[str] = field(default_factory=Counter)


class ProvenanceTracker:
    """Tracks dataset provenance across shards and emits DATA_PROVENANCE.md + JSON manifest."""

    def __init__(self, run_name: str = "unrealistic-alpha-450m") -> None:
        self.run_name = run_name
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.sources: dict[str, SourceStats] = {}
        self.shards: list[dict[str, Any]] = []

    def register_source(self, name: str, hf_id: str, declared_license: str, bucket: str) -> None:
        if name not in self.sources:
            self.sources[name] = SourceStats(
                declared_license=declared_license,
                bucket=bucket,
                hf_id=hf_id,
            )

    def record_accept(self, name: str, token_count: int, text_bytes: int) -> None:
        stats = self.sources[name]
        stats.accepted_docs += 1
        stats.tokens += token_count
        stats.utf8_bytes += text_bytes

    def record_reject(self, name: str, reason: str) -> None:
        stats = self.sources[name]
        stats.rejected_docs += 1
        stats.rejection_reasons[reason] += 1

    def record_shard(self, shard_name: str, num_sequences: int, num_tokens: int, sha256: str) -> None:
        self.shards.append(
            {
                "shard": shard_name,
                "sequences": num_sequences,
                "tokens": num_tokens,
                "sha256": sha256,
            }
        )

    def to_manifest(self) -> dict[str, Any]:
        total_tokens = sum(s.tokens for s in self.sources.values())
        bucket_tokens: dict[str, int] = defaultdict(int)
        for s in self.sources.values():
            bucket_tokens[s.bucket] += s.tokens

        return {
            "run_name": self.run_name,
            "created_at_utc": self.created_at,
            "allowed_licenses": sorted(ALLOWED_LICENSES),
            "excluded_sources": list(EXCLUDED_SOURCE_SUBSTRINGS),
            "total_tokens": total_tokens,
            "bucket_tokens": dict(bucket_tokens),
            "sources": {
                name: {
                    "hf_id": s.hf_id,
                    "bucket": s.bucket,
                    "declared_license": s.declared_license,
                    "accepted_docs": s.accepted_docs,
                    "rejected_docs": s.rejected_docs,
                    "tokens": s.tokens,
                    "utf8_bytes": s.utf8_bytes,
                    "rejection_reasons": dict(s.rejection_reasons),
                }
                for name, s in self.sources.items()
            },
            "shards": self.shards,
        }

    def render_markdown_card(self) -> str:
        manifest = self.to_manifest()
        total_tokens = max(1, manifest["total_tokens"])
        lines = [
            f"# Data Provenance Card — `{self.run_name}`",
            "",
            f"- **Generated (UTC):** {self.created_at}",
            f"- **Total Packed Tokens:** {manifest['total_tokens']:,}",
            f"- **Total Shards:** {len(self.shards)}",
            "- **Strict License Policy:** CC0 / CC-BY / ODC-BY / MIT / Apache-2.0 / BSD / ISC / Unlicense only",
            "- **Explicit Exclusions:** Raw pre-1928 books, raw government filings, unverified web scrapes",
            "",
            "## Source Breakdown",
            "",
            "| Source | Bucket | HF Repo | Declared License | Accepted Docs | Rejected Docs | Tokens | Share |",
            "|---|---|---|---|---:|---:|---:|---:|",
        ]
        for name, info in manifest["sources"].items():
            share = 100.0 * info["tokens"] / total_tokens
            lines.append(
                f"| `{name}` | {info['bucket']} | `{info['hf_id']}` | {info['declared_license']} | "
                f"{info['accepted_docs']:,} | {info['rejected_docs']:,} | {info['tokens']:,} | {share:.2f}% |"
            )
        lines.append("")
        return "\n".join(lines)

    def save(self, output_dir: str | Path) -> tuple[Path, Path]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        manifest_path = out / "provenance_manifest.json"
        card_path = out / "DATA_PROVENANCE.md"
        manifest_path.write_text(json.dumps(self.to_manifest(), indent=2), encoding="utf-8")
        card_path.write_text(self.render_markdown_card(), encoding="utf-8")
        return manifest_path, card_path
