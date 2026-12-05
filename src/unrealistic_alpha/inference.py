"""Reproducible ChatML + optional SymPy tool-execution inference for Unrealistic-Alpha 450M."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from typing import Any

from unrealistic_alpha.post_train_prep import DEFAULT_SYSTEM_PROMPT, format_chatml

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def build_prompt(user_prompt: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
    """Format a single-turn user query into the canonical ChatML assistant prompt."""
    return format_chatml([{"role": "user", "content": user_prompt}], system_prompt=system_prompt) + "<|im_start|>assistant\n"


def extract_python_tool_code(text: str) -> str | None:
    """Parse Python code from a <tool_call>{"name": "python", "args": {"code": ...}}</tool_call> block."""
    match = _TOOL_CALL_RE.search(text)
    if not match:
        return None
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict) or payload.get("name") != "python":
        return None
    args = payload.get("args")
    if not isinstance(args, dict) or not isinstance(args.get("code"), str):
        return None
    return args["code"]


def execute_python_tool_sandboxed(code: str, timeout_s: float = 3.0, max_chars: int = 512) -> str:
    """Execute bounded math/SymPy snippets in an isolated subprocess with empty minimal environment."""
    if not code.strip():
        return "Error: empty code block"
    if len(code) > 2000:
        return "Error: code exceeds 2000 char budget"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={"PATH": "/usr/bin:/bin"},
            check=False,
        )
        out = proc.stdout.strip() if proc.returncode == 0 else f"Error: {proc.stderr.strip()}"
        out = out or "(no output)"
        return out[:max_chars]
    except subprocess.TimeoutExpired:
        return f"Error: execution timed out after {timeout_s}s"
    except Exception as exc:
        return f"Error: {exc}"


def _run_hf_generation(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    stop_ids: list[int],
    max_new_tokens: int,
    temperature: float,
) -> str:
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    do_sample = temperature > 0.0
    out_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        eos_token_id=stop_ids or tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    gen_ids = out_ids[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def generate_response(
    model_id: str,
    user_prompt: str,
    revision: str = "main",
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    seed: int = 42,
    smoke: bool = False,
    enable_tools: bool = True,
    max_tool_rounds: int = 2,
) -> str:
    """Run deterministic HuggingFace inference with optional bounded Python/SymPy tool execution."""
    prompt = build_prompt(user_prompt)
    if smoke:
        return (
            "<think>Smoke-mode check: model weights not loaded locally.</think>\n"
            f"Prompt tokens formatted cleanly ({len(prompt)} chars)."
        )

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    stop_ids = [
        tid
        for tok_str in ("<|im_end|>", "<|endoftext|>")
        if (tid := tokenizer.convert_tokens_to_ids(tok_str)) is not None and tid != tokenizer.unk_token_id
    ]

    transcript = prompt
    collected: list[str] = []
    for _ in range(max(1, max_tool_rounds + 1 if enable_tools else 1)):
        chunk = _run_hf_generation(
            model=model,
            tokenizer=tokenizer,
            prompt_text=transcript,
            stop_ids=stop_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        collected.append(chunk)
        code = extract_python_tool_code(chunk) if enable_tools else None
        if not code:
            break
        tool_out = execute_python_tool_sandboxed(code)
        tool_resp_block = f"\n<tool_response>{tool_out}</tool_response>\n"
        collected.append(tool_resp_block.strip())
        transcript = f"{transcript}{chunk}{tool_resp_block}"
    return "\n".join(collected).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible inference for Unrealistic-Alpha 450M.")
    parser.add_argument("--model", type=str, default="DoctorJhatka/unrealistic-alpha-450m")
    parser.add_argument("--revision", type=str, default="main")
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-tools", action="store_true", help="Disable sandboxed Python/SymPy <tool_call> execution.")
    parser.add_argument("--max-tool-rounds", type=int, default=2)
    args = parser.parse_args()

    print(
        generate_response(
            model_id=args.model,
            user_prompt=args.prompt,
            revision=args.revision,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            seed=args.seed,
            smoke=args.smoke,
            enable_tools=not args.no_tools,
            max_tool_rounds=args.max_tool_rounds,
        )
    )


if __name__ == "__main__":
    main()
