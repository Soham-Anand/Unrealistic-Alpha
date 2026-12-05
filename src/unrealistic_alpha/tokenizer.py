"""Train a custom TPU-aligned Byte-Level BPE tokenizer strictly on CC0 / CC-BY samples."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

SPECIAL_TOKENS: list[str] = [
    "<|endoftext|>",
    "<|bos|>",
    "<|pad|>",
    "<|unk|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
]

CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)

# Built-in CC0/CC-BY style scientific & Python corpus for fast offline smoke-testing
SMOKE_CORPUS: list[str] = [
    "In quantum mechanics, the Schrödinger equation governs how a quantum state evolves over time.",
    "Newton's second law states that force equals the time derivative of momentum: F = dp/dt.",
    "The laws of thermodynamics constrain energy conservation and entropy production in closed systems.",
    "DNA replication proceeds semi-conservatively via DNA polymerase from the 5' to 3' direction.",
    "def binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
    "import numpy as np\n\ndef rms_norm(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:\n    return x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)\n",
    "Theorem (Bayes): P(A | B) = P(B | A) * P(A) / P(B), provided P(B) > 0.",
    "Modern transformers pair Rotary Position Embeddings (RoPE) with SwiGLU feed-forward layers and GQA.",
]


def build_bpe_tokenizer(vocab_size: int = 49_152, min_frequency: int = 2) -> tuple[Tokenizer, trainers.BpeTrainer]:
    """Construct a Byte-Level BPE tokenizer with TPU-aligned vocabulary size."""
    if vocab_size % 128 != 0:
        raise ValueError(f"vocab_size ({vocab_size}) must be a multiple of 128 for TPU efficiency.")

    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    # Split digits individually (0-9) so numbers generalize cleanly for compact 450M arithmetic.
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    return tokenizer, trainer


def _apply_post_processor(tokenizer: Tokenizer) -> None:
    if tokenizer.token_to_id("<|endoftext|>") is None or tokenizer.token_to_id("<|im_end|>") is None:
        raise RuntimeError("Missing required special tokens after tokenizer training.")
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)


def save_hf_tokenizer(tokenizer: Tokenizer, output_dir: str | Path, model_max_length: int = 2048) -> Path:
    """Save tokenizer in HuggingFace PreTrainedTokenizerFast-compatible layout with ChatML template."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out / "tokenizer.json"))

    extra_specials = [tok for tok in SPECIAL_TOKENS if tok not in {"<|endoftext|>", "<|bos|>", "<|pad|>", "<|unk|>"}]
    tokenizer_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<|bos|>",
        "eos_token": "<|endoftext|>",
        "pad_token": "<|pad|>",
        "unk_token": "<|unk|>",
        "additional_special_tokens": extra_specials,
        "chat_template": CHATML_TEMPLATE,
        "model_max_length": model_max_length,
        "clean_up_tokenization_spaces": False,
    }
    special_tokens_map = {
        "bos_token": "<|bos|>",
        "eos_token": "<|endoftext|>",
        "pad_token": "<|pad|>",
        "unk_token": "<|unk|>",
        "additional_special_tokens": extra_specials,
    }
    (out / "tokenizer_config.json").write_text(json.dumps(tokenizer_config, indent=2), encoding="utf-8")
    (out / "special_tokens_map.json").write_text(json.dumps(special_tokens_map, indent=2), encoding="utf-8")
    return out


def train_tokenizer_from_iterator(
    texts: Iterable[str],
    output_dir: str | Path,
    vocab_size: int = 49_152,
    min_frequency: int = 2,
    model_max_length: int = 2048,
) -> Tokenizer:
    """Train and persist a custom Byte-Level BPE tokenizer from an iterator of vetted texts."""
    tokenizer, trainer = build_bpe_tokenizer(vocab_size=vocab_size, min_frequency=min_frequency)
    tokenizer.train_from_iterator(texts, trainer=trainer)
    _apply_post_processor(tokenizer)
    save_hf_tokenizer(tokenizer, output_dir=output_dir, model_max_length=model_max_length)
    return tokenizer


def iter_hf_tokenizer_sample(
    max_docs_per_source: int = 25_000,
    max_chars_per_source: int = 4_000_000,
    max_chars_per_doc: int = 64_000,
    seed: int = 42,
) -> Iterator[str]:
    """Stream a balanced multi-domain sample capped cleanly per source so books don't crowd out STEM/code."""
    from unrealistic_alpha.config import STAGE1_SOURCES, extract_source_text, load_hf_source_stream
    from unrealistic_alpha.provenance import passes_text_quality

    seen_datasets: set[tuple[str, str | None, str | None, str]] = set()
    for src in STAGE1_SOURCES:
        extra_key = src.name if src.hf_id == "HuggingFaceTB/openstax_paragraphs" else ""
        dataset_key = (src.hf_id, src.hf_config, src.hf_data_files, extra_key)
        if dataset_key in seen_datasets:
            continue
        seen_datasets.add(dataset_key)
        ds = load_hf_source_stream(src, seed=seed, buffer_size=32)

        yielded = 0
        yielded_chars = 0
        for row in ds:
            text = extract_source_text(row, src)
            ok, _ = passes_text_quality(text, quality_filter=src.quality_filter, metadata=row)
            if not ok:
                continue
            snippet = text[:max_chars_per_doc]
            yield snippet
            yielded += 1
            yielded_chars += len(snippet)
            if yielded >= max_docs_per_source or (max_chars_per_source > 0 and yielded_chars >= max_chars_per_source):
                break
        print(f"[tokenizer] sampled {src.name}: {yielded} docs ({yielded_chars:,} chars)", flush=True)


def measure_tokenizer_efficiency(tokenizer: Tokenizer, domain_samples: dict[str, list[str]]) -> dict[str, Any]:
    """Audit chars/token, single-digit tokenization, and atomic special tokens across domains (Gate #6)."""
    metrics: dict[str, Any] = {"domains": {}}
    for domain, texts in domain_samples.items():
        total_chars = sum(len(t) for t in texts)
        total_tokens = sum(len(tokenizer.encode(t).ids) for t in texts)
        metrics["domains"][domain] = {
            "chars": total_chars,
            "tokens": total_tokens,
            "chars_per_token": total_chars / max(1, total_tokens),
        }

    digit_tokens = tokenizer.encode("2026 + 1357 = 3383").tokens
    # Individual digits must remain single-character tokens cleanly separable in arithmetic expressions.
    digits_ok = all(ch in digit_tokens for ch in ("2", "0", "6", "1", "3", "5", "7", "8"))
    specials_ok = all(
        tokenizer.token_to_id(tok) in tokenizer.encode(f" {tok} ").ids
        for tok in ("<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")
    )
    metrics["digits_individual"] = digits_ok
    metrics["control_tokens_atomic"] = specials_ok
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom CC0/CC-BY BPE tokenizer for Unrealistic-Alpha.")
    parser.add_argument("--mode", choices=["smoke", "hf"], default="hf")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/tokenizer"))
    parser.add_argument("--vocab-size", type=int, default=49_152)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--max-docs-per-source", type=int, default=25_000)
    parser.add_argument("--max-chars-per-source", type=int, default=4_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--push-to-hub", type=str, default=None, help="Optional HF repo ID to upload tokenizer.")
    args = parser.parse_args()

    if args.mode == "smoke":
        texts: Iterable[str] = SMOKE_CORPUS * 10
        vocab_size = min(args.vocab_size, 512) if args.vocab_size == 49_152 else args.vocab_size
    else:
        texts = iter_hf_tokenizer_sample(
            max_docs_per_source=args.max_docs_per_source,
            max_chars_per_source=args.max_chars_per_source,
            seed=args.seed,
        )
        vocab_size = args.vocab_size

    tok = train_tokenizer_from_iterator(
        texts=texts,
        output_dir=args.output_dir,
        vocab_size=vocab_size,
        min_frequency=args.min_frequency,
    )
    print(f"Saved tokenizer (vocab={tok.get_vocab_size()}) to {args.output_dir}")

    if args.push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.push_to_hub, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(args.output_dir),
            repo_id=args.push_to_hub,
            repo_type="model",
            commit_message=f"Upload custom CC0/CC-BY BPE tokenizer (vocab={tok.get_vocab_size()})",
        )
        print(f"Uploaded tokenizer to https://huggingface.co/{args.push_to_hub}")


if __name__ == "__main__":
    main()
