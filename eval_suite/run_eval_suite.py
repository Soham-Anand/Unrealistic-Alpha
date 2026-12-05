"""7-Gate capability evaluation suite + training_metrics.csv logger for Unrealistic-Alpha."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any


class MetricsLogger:
    """Append training step metrics (step, stage, tokens, loss, lr, tokens_per_sec) to training_metrics.csv."""

    FIELDNAMES = ["step", "stage", "tokens_seen", "train_loss", "val_loss", "learning_rate", "tokens_per_sec"]

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
                writer.writeheader()

    def log(
        self,
        step: int,
        stage: str,
        tokens_seen: int,
        train_loss: float,
        learning_rate: float,
        tokens_per_sec: float,
        val_loss: float | None = None,
    ) -> None:
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
            writer.writerow(
                {
                    "step": step,
                    "stage": stage,
                    "tokens_seen": tokens_seen,
                    "train_loss": f"{train_loss:.6f}",
                    "val_loss": "" if val_loss is None else f"{val_loss:.6f}",
                    "learning_rate": f"{learning_rate:.8e}",
                    "tokens_per_sec": f"{tokens_per_sec:.2f}",
                }
            )


def score_probe(probe: dict[str, Any], response: str) -> bool:
    """Verify JSON schema keys, expected regex, and negative/forbidden constraints."""
    forbidden = probe.get("forbidden_regex")
    if forbidden and re.search(forbidden, response, flags=re.IGNORECASE | re.DOTALL) is not None:
        return False

    if "required_keys" in probe:
        try:
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", response.strip(), flags=re.IGNORECASE | re.DOTALL)
            parsed = json.loads(cleaned)
            return isinstance(parsed, dict) and all(k in parsed for k in probe["required_keys"])
        except Exception:
            return False

    pattern = probe.get("expected_regex")
    if pattern:
        return re.search(pattern, response, flags=re.IGNORECASE | re.DOTALL) is not None
    return False


def evaluate_probes(probes_path: Path, responder: Callable[[str], str]) -> dict[str, Any]:
    """Run probes in stem_probes.jsonl and return overall + per-category + tool-calibration stats."""
    probes = [json.loads(line) for line in probes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    passed = 0
    results: list[dict[str, Any]] = []
    by_cat: dict[str, list[int]] = defaultdict(list)

    for probe in probes:
        resp = responder(probe["prompt"])
        ok = score_probe(probe, resp)
        passed += int(ok)
        cat = str(probe["category"])
        by_cat[cat].append(int(ok))
        results.append({"id": probe["id"], "category": cat, "passed": ok})

    per_category = {cat: sum(vals) / len(vals) for cat, vals in by_cat.items()}
    neg_vals = by_cat.get("tool_negative_calib", [])
    tool_overtrigger_rate = (1.0 - (sum(neg_vals) / len(neg_vals))) if neg_vals else 0.0
    return {
        "total": len(probes),
        "passed": passed,
        "accuracy": passed / max(1, len(probes)),
        "per_category": per_category,
        "tool_overtrigger_rate": tool_overtrigger_rate,
        "results": results,
    }


def evaluate_math_tool_comparison(
    no_tool_responder: Callable[[str], str],
    with_tool_responder: Callable[[str], str],
    count: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare held-out SymPy math & negative-calibration accuracy WITHOUT vs WITH tools (Gate #3)."""
    from unrealistic_alpha.math_synth import generate_math_records

    records = generate_math_records(count=count, seed=seed, split="eval")
    no_tool_ok = 0
    with_tool_ok = 0
    overtrigger_errors = 0
    neg_count = 0

    for rec in records:
        probe_no = {"expected_regex": rec["expected_regex"]}
        probe_with = dict(probe_no)
        if rec.get("is_negative_calibration"):
            neg_count += 1
            probe_with["forbidden_regex"] = r"<tool_call>"
        resp_no = no_tool_responder(rec["prompt"])
        resp_with = with_tool_responder(rec["prompt"])
        no_tool_ok += int(score_probe(probe_no, resp_no))
        ok_w = score_probe(probe_with, resp_with)
        with_tool_ok += int(ok_w)
        if rec.get("is_negative_calibration") and "<tool_call>" in resp_with:
            overtrigger_errors += 1

    return {
        "total": len(records),
        "accuracy_no_tools": no_tool_ok / max(1, len(records)),
        "accuracy_with_tools": with_tool_ok / max(1, len(records)),
        "tool_overtrigger_rate": overtrigger_errors / max(1, neg_count),
    }


def evaluate_stage_ablation(
    stage1_metrics: dict[str, float],
    stage2_metrics: dict[str, float],
) -> dict[str, Any]:
    """Evaluate Stage 1-only vs Stage 1 + Stage 2 checkpoint delta across val loss & domains (Gate #1)."""
    val1 = stage1_metrics.get("val_loss", float("inf"))
    val2 = stage2_metrics.get("val_loss", float("inf"))
    acc1 = stage1_metrics.get("accuracy", 0.0)
    acc2 = stage2_metrics.get("accuracy", 0.0)
    improved_val = val2 <= val1
    no_regression_acc = acc2 >= acc1 - 0.01
    return {
        "stage1_val_loss": val1,
        "stage2_val_loss": val2,
        "val_loss_delta": val2 - val1,
        "stage1_accuracy": acc1,
        "stage2_accuracy": acc2,
        "accuracy_delta": acc2 - acc1,
        "promote_stage2": bool(improved_val and no_regression_acc),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 7-Gate STEM/Math/History/Everyday/Tool capability probes.")
    parser.add_argument("--probes", type=Path, default=Path("eval_suite/stem_probes.jsonl"))
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--revision", type=str, default="main")
    args = parser.parse_args()

    if args.model is None:
        reference = {
            "d/dx (x^4": "4x^3 - 6x",
            "first law of thermodynamics": "By conservation of energy, dU = Q - W.",
            "hereditary genetic": "DNA stores hereditary genetic information.",
            "1787 document": "The United States Constitution.",
            "misunderstanding calmly": "Listen actively and communicate calmly and honestly.",
            "numbered list": "1. Clean sunlight reduces carbon emissions.\n2. Modular solar lowers long-term energy bills.",
            "Oxygen": '{"symbol": "O", "atomic_number": 8}',
            "python tool": '<tool_call>{"name": "python", "args": {"code": "print(12*13)"}}</tool_call>',
            "7 + 5": "12",
            "tungsten": "Not found in context.",
            "square(x)": "def square(x):\n    return x * x",
        }

        def responder(prompt: str) -> str:
            for key, ans in reference.items():
                if key in prompt:
                    return ans
            return ""
    else:
        from unrealistic_alpha.inference import generate_response

        def responder(prompt: str) -> str:
            return generate_response(args.model, prompt, revision=args.revision)

    summary = evaluate_probes(args.probes, responder)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
