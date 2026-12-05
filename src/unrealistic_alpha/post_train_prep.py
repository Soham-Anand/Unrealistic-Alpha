"""Curate commercial Apache-2.0 ChatML SFT + DPO datasets (OASST1/2, DPI non-SA, GSM8K, OpenStax, SymPy)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

DEFAULT_SYSTEM_PROMPT = (
    "You are Unrealistic-Alpha, a helpful, concise STEM, Mathematics, History, and Everyday AI assistant. "
    "Reason accurately step by step, emit valid JSON or <tool_call> blocks only when helpful or requested, "
    "and say 'Not found in context' when a provided context lacks the answer."
)

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_GSM8K_CALC_RE = re.compile(r"<<[^<>]+>>")
_OASST_BAD_LABELS: frozenset[str] = frozenset(
    {
        "spam",
        "lang_mismatch",
        "pii",
        "not_appropriate",
        "hate_speech",
        "sexual_content",
        "violence",
        "toxicity",
        "fails_task",
    }
)


def extract_think_token_count(text: str, tokenizer: Tokenizer) -> int:
    """Count total tokens inside <think>...</think> blocks."""
    total = 0
    for block in _THINK_RE.findall(text):
        total += len(tokenizer.encode(block).ids)
    return total


def passes_think_budget(text: str, tokenizer: Tokenizer, max_think_tokens: int = 256) -> bool:
    """Ensure compact CoT (<think> capped at <= 256 tokens) so a 450M model never rambles."""
    return extract_think_token_count(text, tokenizer) <= max_think_tokens


def classify_sft_capability(messages: list[dict[str, str]]) -> str:
    """Tag conversation into target capability buckets for balanced 450M SFT curation."""
    joined = "\n".join(m.get("content", "") for m in messages)
    lower = joined.lower()
    if "<tool_call>" in joined or "<tool_response>" in joined:
        return "tool_call"
    if "not found in context" in lower or ("context:" in lower and "question:" in lower):
        return "rag_grounded"
    if "json" in lower and ("schema" in lower or ("{" in joined and "}" in joined)):
        return "structured_json"
    if "<think>" in joined:
        return "compact_cot"
    return "general_instruct"


def format_chatml(messages: list[dict[str, str]], system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
    """Render messages into canonical ChatML format."""
    has_system = bool(messages and messages[0].get("role") == "system")
    normalized = messages if has_system else [{"role": "system", "content": system_prompt}, *messages]
    parts = [f"<|im_start|>{m['role']}\n{m['content'].strip()}<|im_end|>\n" for m in normalized]
    return "".join(parts)


def tokenize_and_mask_chatml(
    messages: list[dict[str, str]],
    tokenizer: Tokenizer,
    max_seq_len: int = 2048,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> dict[str, list[int]] | None:
    """Tokenize ChatML conversation and mask non-assistant tokens with -100.

    Assistant replies AND their terminating <|im_end|> token remain unmasked so the 450M
    model learns exact stop-token placement without wasting capacity predicting user turns.
    """
    has_system = bool(messages and messages[0].get("role") == "system")
    normalized = messages if has_system else [{"role": "system", "content": system_prompt}, *messages]

    input_ids: list[int] = []
    labels: list[int] = []

    for msg in normalized:
        role = msg["role"].strip()
        prefix = f"<|im_start|>{role}\n"
        body = f"{msg['content'].strip()}<|im_end|>\n"

        prefix_ids = tokenizer.encode(prefix).ids
        body_ids = tokenizer.encode(body).ids

        input_ids.extend(prefix_ids)
        labels.extend([-100] * len(prefix_ids))

        input_ids.extend(body_ids)
        if role == "assistant":
            labels.extend(body_ids)
        else:
            labels.extend([-100] * len(body_ids))

    if len(input_ids) > max_seq_len or not any(lbl != -100 for lbl in labels):
        return None
    return {"input_ids": input_ids, "labels": labels}


def _has_flagged_oasst_labels(row: dict[str, Any]) -> bool:
    labels = row.get("labels")
    if isinstance(labels, dict):
        names = labels.get("name")
        values = labels.get("value")
        if isinstance(names, list) and isinstance(values, list):
            for name, val in zip(names, values):
                if str(name) in _OASST_BAD_LABELS and isinstance(val, (int, float)) and float(val) >= 0.5:
                    return True
            return False
        for name, val in labels.items():
            if str(name) in _OASST_BAD_LABELS and isinstance(val, (int, float)) and float(val) >= 0.5:
                return True
    return False


def _is_clean_oasst_node(row: dict[str, Any]) -> bool:
    """Enforce non-synthetic, English, non-deleted, peer-reviewed, PII/spam-free OASST node status."""
    if not row.get("message_id"):
        return False
    if row.get("role") not in {"prompter", "assistant"}:
        return False
    if str(row.get("lang") or "").strip().lower() != "en":
        return False
    if row.get("deleted") is True:
        return False
    if row.get("synthetic") is True:
        return False
    if row.get("review_result") is not True:
        return False
    if _has_flagged_oasst_labels(row):
        return False
    return bool(str(row.get("text") or "").strip())


def _build_vetted_oasst_index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(r["message_id"]): r for r in rows if _is_clean_oasst_node(r)}


def _reconstruct_vetted_oasst_chain(
    start_row: dict[str, Any],
    by_id: dict[str, dict[str, Any]],
) -> list[dict[str, str]] | None:
    """Walk parent_id strictly through vetted nodes; reject if chain breaks before root (parent_id is None)."""
    chain: list[dict[str, str]] = []
    curr: dict[str, Any] | None = start_row
    visited: set[str] = set()
    root_node: dict[str, Any] | None = None

    while curr is not None:
        mid = str(curr["message_id"])
        if mid in visited:
            return None
        visited.add(mid)
        role = "user" if curr["role"] == "prompter" else "assistant"
        chain.append({"role": role, "content": str(curr["text"]).strip()})
        root_node = curr
        pid = curr.get("parent_id")
        if pid is None:
            break
        curr = by_id.get(str(pid))
        if curr is None:
            # Ancestor missing or failed vetting -> truncate/drop cleanly rather than stitching orphan tail.
            return None

    if root_node is None or root_node.get("parent_id") is not None:
        return None
    chain.reverse()
    if not chain or chain[0]["role"] != "user":
        return None
    for idx in range(1, len(chain)):
        if chain[idx]["role"] == chain[idx - 1]["role"]:
            return None
    return chain


def extract_oasst_sft_conversations(
    rows: list[dict[str, Any]],
    max_items: int = 40_000,
    source_name: str = "oasst2",
) -> list[dict[str, Any]]:
    """Extract highest-ranked English assistant threads with full ancestor-chain vetting."""
    by_id = _build_vetted_oasst_index(rows)
    results: list[dict[str, Any]] = []

    for row in rows:
        mid = row.get("message_id")
        if not mid or str(mid) not in by_id:
            continue
        if row.get("role") != "assistant" or row.get("rank") != 0:
            continue
        chain = _reconstruct_vetted_oasst_chain(row, by_id)
        if chain is None or len(chain) < 2:
            continue
        results.append({"messages": chain, "source": source_name, "capability": classify_sft_capability(chain)})
        if len(results) >= max_items:
            break
    return results


def extract_oasst2_sft_conversations(
    rows: list[dict[str, Any]],
    max_items: int = 40_000,
) -> list[dict[str, Any]]:
    return extract_oasst_sft_conversations(rows, max_items=max_items, source_name="oasst2")


def extract_oasst_dpo_pairs(
    rows: list[dict[str, Any]],
    max_pairs: int = 10_000,
    source_name: str = "oasst2",
) -> list[dict[str, Any]]:
    """Build chosen/rejected preference pairs from fully vetted OASST sibling trees."""
    by_id = _build_vetted_oasst_index(rows)
    children: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in by_id.values():
        if row["role"] == "assistant" and row.get("parent_id"):
            children[str(row["parent_id"])].append(row)

    pairs: list[dict[str, Any]] = []
    for pid, siblings in children.items():
        parent_row = by_id.get(pid)
        if parent_row is None or len(siblings) < 2:
            continue
        chosen = [s for s in siblings if s.get("rank") == 0]
        rejected = [s for s in siblings if isinstance(s.get("rank"), int) and s["rank"] >= 2]
        if not chosen or not rejected:
            continue

        prompt_msgs = _reconstruct_vetted_oasst_chain(parent_row, by_id)
        if prompt_msgs is None or prompt_msgs[-1]["role"] != "user":
            continue

        best = chosen[0]
        worst = max(rejected, key=lambda r: int(r["rank"]))
        pairs.append(
            {
                "prompt": format_chatml(prompt_msgs) + "<|im_start|>assistant\n",
                "chosen": str(best["text"]).strip() + "<|im_end|>\n",
                "rejected": str(worst["text"]).strip() + "<|im_end|>\n",
                "source": source_name,
            }
        )
        if len(pairs) >= max_pairs:
            break
    return pairs


def extract_oasst2_dpo_pairs(
    rows: list[dict[str, Any]],
    max_pairs: int = 10_000,
) -> list[dict[str, Any]]:
    return extract_oasst_dpo_pairs(rows, max_pairs=max_pairs, source_name="oasst2")


_DPI_SPLIT_RE = re.compile(r"\n+(?:###\s*)?(?:Answer|Response|Output|Assistant|Solution)\s*:\s*", re.IGNORECASE)


def split_dpi_prompt_response(text: str, meta: dict[str, Any] | None = None) -> tuple[str, str] | None:
    """Split a DPI record into (prompt, response) using metadata['response'] or explicit delimiter markers."""
    cleaned = text.strip()
    if not cleaned:
        return None
    resp_meta = str((meta or {}).get("response") or "").strip()
    if resp_meta and len(cleaned) > len(resp_meta) + 10 and cleaned.endswith(resp_meta):
        prompt_part = cleaned[: -len(resp_meta)].strip()
        if len(prompt_part) >= 10:
            return prompt_part, resp_meta

    match = _DPI_SPLIT_RE.search(cleaned)
    if match:
        prompt_part = cleaned[: match.start()].strip()
        resp_part = cleaned[match.end() :].strip()
        if len(prompt_part) >= 15 and len(resp_part) >= 15:
            return prompt_part, resp_part
    return None


def _extract_dpi_sft_items(max_items: int = 35_000, seed: int = 42) -> list[dict[str, Any]]:
    """Extract strictly non-SA human instruction turns from common-pile/data_provenance_initiative_filtered."""
    from datasets import load_dataset
    from unrealistic_alpha.provenance import passes_text_quality

    ds = load_dataset("common-pile/data_provenance_initiative_filtered", split="train", streaming=True).shuffle(
        seed=seed, buffer_size=64
    )
    items: list[dict[str, Any]] = []
    for row in ds:
        text = str(row.get("text") or "").strip()
        ok, _ = passes_text_quality(text, quality_filter="dpi_non_sa", metadata=row, min_chars=40)
        if not ok:
            continue
        meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        split_pair = split_dpi_prompt_response(text, meta)
        if split_pair is None:
            continue
        prompt_part, resp = split_pair
        dataset_id = str(meta.get("dataset_id") or "dpi")
        msgs = [{"role": "user", "content": prompt_part}, {"role": "assistant", "content": resp}]
        items.append({"messages": msgs, "source": f"dpi:{dataset_id}", "capability": classify_sft_capability(msgs)})
        if len(items) >= max_items:
            break
    return items


def _extract_gsm8k_sft_items(max_items: int = 7_500) -> list[dict[str, Any]]:
    """Convert MIT-licensed crowdsourced openai/gsm8k train set into compact <think> ChatML."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="train")
    items: list[dict[str, Any]] = []
    for row in ds:
        q = str(row.get("question") or "").strip()
        raw_a = str(row.get("answer") or "").strip()
        if not q or "####" not in raw_a:
            continue
        rationale, final_ans = raw_a.rsplit("####", 1)
        clean_rat = _GSM8K_CALC_RE.sub("", rationale).strip()
        ans = final_ans.strip()
        assistant = f"<think>{clean_rat}</think>\nFinal Answer: {ans}"
        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": assistant}]
        items.append({"messages": msgs, "source": "gsm8k_mit", "capability": "compact_cot"})
        if len(items) >= max_items:
            break
    return items


def _extract_openstax_rag_sft_items(max_items: int = 6_000, seed: int = 42) -> list[dict[str, Any]]:
    """Build grounded reading QA, 'Not found in context' refusals, and JSON extraction from OpenStax EN chapters."""
    import random
    from unrealistic_alpha.config import SourceSpec, _iter_openstax_chapter_docs

    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    titles = [
        "World History",
        "U.S. History",
        "University Physics",
        "Biology 2e",
        "Calculus",
        "Chemistry",
        "American Government",
    ]
    unanswerables = [
        "What was the exact serial number of the measurement device used in 1998?",
        "What is the melting point of unobtainium in Kelvin?",
        "Who won the 2034 World Chess Championship?",
    ]
    for src_name in ("openstax_history_social", "openstax_science_bio", "openstax_math"):
        spec = SourceSpec(
            name=src_name,
            hf_id="HuggingFaceTB/openstax_paragraphs",
            hf_config=None,
            split="train",
            bucket="post_train",
            weight=1.0,
            declared_license="CC-BY-4.0",
            quality_filter="openstax_en",
        )
        for doc in _iter_openstax_chapter_docs(spec, seed=seed):
            snippet = doc["text"][:1400].strip()
            book = doc["book_title"]
            ch = doc["chapter_title"]
            if len(snippet) < 250:
                continue
            if len(items) % 3 == 0:
                q = rng.choice(unanswerables)
                msgs = [
                    {"role": "user", "content": f"Context:\n{snippet}\n\nQuestion: {q}"},
                    {"role": "assistant", "content": "Not found in context."},
                ]
                cap = "rag_grounded"
            elif len(items) % 3 == 1:
                payload = json.dumps({"book_title": book, "chapter": ch, "language": "en"}, ensure_ascii=False)
                msgs = [
                    {
                        "role": "user",
                        "content": (
                            f"Context excerpt:\n{snippet[:600]}\n\n"
                            "Return valid JSON with keys 'book_title', 'chapter', and 'language'."
                        ),
                    },
                    {"role": "assistant", "content": payload},
                ]
                cap = "structured_json"
            else:
                msgs = [
                    {
                        "role": "user",
                        "content": f"Context:\n{snippet}\n\nQuestion: Which OpenStax textbook and chapter is this excerpt from?",
                    },
                    {"role": "assistant", "content": f"This excerpt is from '{book}', section '{ch}'."},
                ]
                cap = "rag_grounded"
            items.append({"messages": msgs, "source": f"openstax_rag:{src_name}", "capability": cap})
            if len(items) >= max_items:
                return items
    _ = titles
    return items


def _smoke_sft_and_dpo() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from unrealistic_alpha.math_synth import iter_sympy_dpo_pairs, iter_sympy_sft_conversations

    sft_rows = [
        {
            "source": "sympy_smoke",
            "capability": "compact_cot",
            "messages": [
                {"role": "user", "content": "Compute the derivative of f(x) = x^3 + 2x."},
                {
                    "role": "assistant",
                    "content": "<think>Apply power rule: d/dx(x^3)=3x^2 and d/dx(2x)=2.</think>\n3x^2 + 2",
                },
            ],
        },
        {
            "source": "openstax_smoke",
            "capability": "structured_json",
            "messages": [
                {"role": "user", "content": "Return JSON with keys 'element' and 'atomic_number' for Carbon."},
                {"role": "assistant", "content": '{"element": "Carbon", "atomic_number": 6}'},
            ],
        },
        {
            "source": "openstax_smoke",
            "capability": "rag_grounded",
            "messages": [
                {"role": "user", "content": "Context: Water boils at 100 C at 1 atm.\nQuestion: What is the melting point of iron?"},
                {"role": "assistant", "content": "Not found in context."},
            ],
        },
    ]
    sft_rows.extend(iter_sympy_sft_conversations(count=8, seed=42))
    dpo_rows = iter_sympy_dpo_pairs(count=4, seed=42)
    return sft_rows, dpo_rows


def _normalized_hash(text: str) -> str:
    collapsed = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(collapsed.encode("utf-8")).hexdigest()


def is_benchmark_contaminated(text: str, banned_substrings: set[str] | None = None) -> bool:
    """Reject SFT/DPO examples matching held-out evaluation benchmark prompts."""
    if not banned_substrings:
        return False
    lowered = re.sub(r"\s+", " ", text.strip().lower())
    return any(needle in lowered for needle in banned_substrings)


def build_post_train_datasets(
    tokenizer_path: Path,
    output_dir: Path,
    mode: str = "hf",
    max_seq_len: int = 2048,
    max_think_tokens: int = 256,
    sft_oasst_limit: int = 60_000,
    sft_dpi_limit: int = 35_000,
    sft_sympy_limit: int = 25_000,
    sft_gsm8k_limit: int = 7_500,
    sft_openstax_rag_limit: int = 6_000,
    dpo_oasst_limit: int = 25_000,
    dpo_sympy_limit: int = 10_000,
    banned_eval_prompts: set[str] | None = None,
    push_to_hub: str | None = None,
) -> tuple[Path, Path]:
    """Build audited commercial Apache-2.0 ChatML SFT + DPO JSONL datasets with ancestor & CoT guards."""
    tok = Tokenizer.from_file(str(tokenizer_path))
    output_dir.mkdir(parents=True, exist_ok=True)
    sft_path = output_dir / "sft_train.jsonl"
    dpo_path = output_dir / "dpo_train.jsonl"

    if mode == "smoke":
        sft_raw, dpo_raw = _smoke_sft_and_dpo()
    else:
        from datasets import load_dataset
        from unrealistic_alpha.math_synth import iter_sympy_dpo_pairs, iter_sympy_sft_conversations

        oasst2_rows = list(load_dataset("OpenAssistant/oasst2", split="train"))
        oasst1_rows = list(load_dataset("OpenAssistant/oasst1", split="train"))
        half_oasst = sft_oasst_limit // 2

        sft_raw: list[dict[str, Any]] = []
        sft_raw.extend(extract_oasst_sft_conversations(oasst2_rows, max_items=half_oasst, source_name="oasst2"))
        sft_raw.extend(
            extract_oasst_sft_conversations(oasst1_rows, max_items=sft_oasst_limit - half_oasst, source_name="oasst1")
        )
        sft_raw.extend(_extract_dpi_sft_items(max_items=sft_dpi_limit))
        sft_raw.extend(iter_sympy_sft_conversations(count=sft_sympy_limit, seed=42))
        sft_raw.extend(_extract_gsm8k_sft_items(max_items=sft_gsm8k_limit))
        sft_raw.extend(_extract_openstax_rag_sft_items(max_items=sft_openstax_rag_limit))

        half_dpo = dpo_oasst_limit // 2
        dpo_raw: list[dict[str, Any]] = []
        dpo_raw.extend(extract_oasst_dpo_pairs(oasst2_rows, max_pairs=half_dpo, source_name="oasst2"))
        dpo_raw.extend(extract_oasst_dpo_pairs(oasst1_rows, max_pairs=dpo_oasst_limit - half_dpo, source_name="oasst1"))
        dpo_raw.extend(iter_sympy_dpo_pairs(count=dpo_sympy_limit, seed=42))

    kept_sft = 0
    seen_sft_hashes: set[str] = set()
    with sft_path.open("w", encoding="utf-8") as f:
        for item in sft_raw:
            msgs = item["messages"]
            first_user = next((m["content"] for m in msgs if m.get("role") == "user"), "")
            if is_benchmark_contaminated(first_user, banned_eval_prompts):
                continue
            prompt_hash = _normalized_hash(first_user)
            if prompt_hash in seen_sft_hashes:
                continue
            if not all(passes_think_budget(m["content"], tok, max_think_tokens=max_think_tokens) for m in msgs):
                continue
            masked = tokenize_and_mask_chatml(msgs, tok, max_seq_len=max_seq_len)
            if masked is None:
                continue
            seen_sft_hashes.add(prompt_hash)
            record = {
                "text": format_chatml(msgs),
                "messages": msgs,
                "source": item["source"],
                "capability": item["capability"],
                "num_tokens": len(masked["input_ids"]),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept_sft += 1

    kept_dpo = 0
    seen_dpo_hashes: set[str] = set()
    with dpo_path.open("w", encoding="utf-8") as f:
        for pair in dpo_raw:
            if is_benchmark_contaminated(pair["prompt"], banned_eval_prompts):
                continue
            dpo_hash = _normalized_hash(pair["prompt"] + pair["chosen"])
            if dpo_hash in seen_dpo_hashes:
                continue
            full_chosen = pair["prompt"] + pair["chosen"]
            full_rejected = pair["prompt"] + pair["rejected"]
            if len(tok.encode(full_chosen).ids) > max_seq_len or len(tok.encode(full_rejected).ids) > max_seq_len:
                continue
            if not passes_think_budget(pair["chosen"], tok, max_think_tokens=max_think_tokens):
                continue
            seen_dpo_hashes.add(dpo_hash)
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
            kept_dpo += 1

    print(f"Wrote {kept_sft} SFT rows -> {sft_path}; {kept_dpo} DPO pairs -> {dpo_path}")

    if push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.create_repo(repo_id=push_to_hub, repo_type="dataset", exist_ok=True)
        for p in (sft_path, dpo_path):
            api.upload_file(
                path_or_fileobj=str(p),
                path_in_repo=f"post_train/{p.name}",
                repo_id=push_to_hub,
                repo_type="dataset",
                commit_message=f"Upload audited {p.name}",
            )
    return sft_path, dpo_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate audited commercial Apache-2.0 SFT + DPO ChatML datasets.")
    parser.add_argument("--tokenizer", type=Path, default=Path("artifacts/tokenizer/tokenizer.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/post_train"))
    parser.add_argument("--mode", choices=["smoke", "hf"], default="hf")
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-think-tokens", type=int, default=256)
    parser.add_argument("--push-to-hub", type=str, default=None)
    args = parser.parse_args()

    build_post_train_datasets(
        tokenizer_path=args.tokenizer,
        output_dir=args.output_dir,
        mode=args.mode,
        max_seq_len=args.max_seq_len,
        max_think_tokens=args.max_think_tokens,
        push_to_hub=args.push_to_hub,
    )


if __name__ == "__main__":
    main()
