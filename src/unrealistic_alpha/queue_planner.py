"""Automated Hugging Face shard queue planner and self-healing gap detector."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

STAGE_SPECS: dict[str, dict[str, int]] = {
    "stage1": {"total_shards": 225, "tokens_per_shard": 400_000_000},
    "stage2": {"total_shards": 32, "tokens_per_shard": 312_500_000},
}


def compute_missing_shard_slices(
    existing_shards: set[int],
    stage: str,
    shards_per_job: int = 7,
    max_workers: int = 4,
    has_val_file: bool = True,
    min_shard: int = 0,
) -> list[dict[str, Any]]:
    """Group missing shard indices into up to max_workers contiguous worker slices."""
    if stage not in STAGE_SPECS:
        raise ValueError(f"Unknown stage '{stage}'; expected one of {sorted(STAGE_SPECS)}")
    if shards_per_job < 1 or max_workers < 1:
        raise ValueError("shards_per_job and max_workers must be >= 1")

    spec = STAGE_SPECS[stage]
    total_shards = spec["total_shards"]
    tokens_per_shard = spec["tokens_per_shard"]
    start_floor = max(0, min_shard)
    missing = [idx for idx in range(start_floor, total_shards) if idx not in existing_shards]
    if not missing:
        return []

    slices: list[dict[str, Any]] = []
    run_start = missing[0]
    run_len = 1
    filled_workers = False

    for idx in missing[1:]:
        if idx == run_start + run_len and run_len < shards_per_job:
            run_len += 1
        else:
            slices.append(
                {
                    "worker": len(slices),
                    "skip": False,
                    "stage": stage,
                    "shard_start": run_start,
                    "max_shards": run_len,
                    "tokens_per_shard": tokens_per_shard,
                    "build_val": False,
                }
            )
            if len(slices) >= max_workers:
                filled_workers = True
                break
            run_start = idx
            run_len = 1

    if not filled_workers:
        slices.append(
            {
                "worker": len(slices),
                "skip": False,
                "stage": stage,
                "shard_start": run_start,
                "max_shards": run_len,
                "tokens_per_shard": tokens_per_shard,
                "build_val": False,
            }
        )

    if slices and not has_val_file:
        slices[0]["build_val"] = True
    return slices


def scan_hf_stage_state(api: Any, repo_id: str, stage: str) -> tuple[set[int], bool]:
    """List completed shard indices and validation shard presence for a stage on HF Hub."""
    pattern = re.compile(rf"^{re.escape(stage)}_shard_(\d+)\.jsonl\.zst$")
    val_name = f"{stage}_val.jsonl.zst"
    shards: set[int] = set()
    has_val = False

    try:
        entries = list(api.list_repo_tree(repo_id, path_in_repo=stage, recursive=False, repo_type="dataset"))
    except Exception as exc:
        msg = str(exc)
        if "404" in msg or "Entry Not Found" in msg or "does not exist" in msg:
            return set(), False
        raise

    for entry in entries:
        rel = getattr(entry, "rfilename", None) or getattr(entry, "path", "")
        name = Path(str(rel)).name
        if name == val_name:
            has_val = True
            continue
        match = pattern.match(name)
        if match:
            shards.add(int(match.group(1)))
    return shards, has_val


def plan_hf_queue_wave(
    repo_id: str,
    stage_mode: str = "auto",
    shards_per_job: int = 7,
    max_workers: int = 4,
    min_shard_override: int | None = None,
    api: Any | None = None,
) -> dict[str, Any]:
    """Inspect HF dataset repo and compute the next parallel worker wave."""
    if stage_mode not in {"auto", "stage1", "stage2"}:
        raise ValueError(f"Invalid stage_mode={stage_mode!r}")

    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN"))

    s1_shards, s1_val = scan_hf_stage_state(api, repo_id, "stage1")
    s2_shards, s2_val = scan_hf_stage_state(api, repo_id, "stage2")
    total_existing_all = len(s1_shards) + len(s2_shards)

    if stage_mode == "stage1":
        candidate_stages = ["stage1"]
    elif stage_mode == "stage2":
        candidate_stages = ["stage2"]
    else:
        candidate_stages = ["stage1", "stage2"]

    state_map = {"stage1": (s1_shards, s1_val), "stage2": (s2_shards, s2_val)}
    chosen_stage = candidate_stages[-1]
    chosen_slices: list[dict[str, Any]] = []

    for st in candidate_stages:
        existing, has_val = state_map[st]
        floor = min_shard_override if (min_shard_override is not None and st == candidate_stages[0]) else 0
        slices = compute_missing_shard_slices(
            existing_shards=existing,
            stage=st,
            shards_per_job=shards_per_job,
            max_workers=max_workers,
            has_val_file=has_val,
            min_shard=floor,
        )
        if slices:
            chosen_stage = st
            chosen_slices = slices
            break

    done = len(chosen_slices) == 0
    matrix_obj = {"include": [{"worker": 0, "skip": True}]} if done else {"include": chosen_slices}
    chosen_existing, chosen_val = state_map[chosen_stage]
    spec = STAGE_SPECS[chosen_stage]
    return {
        "done": done,
        "stage": chosen_stage,
        "total_shards": spec["total_shards"],
        "existing_in_stage": len(chosen_existing),
        "has_val": chosen_val,
        "stage1_existing": len(s1_shards),
        "stage2_existing": len(s2_shards),
        "total_existing_all": total_existing_all,
        "slices": chosen_slices,
        "matrix_json": json.dumps(matrix_obj, separators=(",", ":")),
    }


def dispatch_next_wave_if_needed(
    *,
    repo_id: str,
    before_total: int,
    stage_mode: str,
    shards_per_job: int,
    max_workers: int,
    max_waves: int,
    github_repo: str,
    gh_token: str,
    workflow_file: str = "build_shards.yml",
    github_api_url: str = "https://api.github.com",
    api: Any | None = None,
    opener: Any | None = None,
) -> dict[str, Any]:
    """Verify shard progress after a wave and dispatch the next workflow run if needed."""
    import urllib.error
    import urllib.request

    after_plan = plan_hf_queue_wave(
        repo_id=repo_id,
        stage_mode=stage_mode,
        shards_per_job=shards_per_job,
        max_workers=max_workers,
        api=api,
    )
    after_total = int(after_plan["total_existing_all"])
    done = bool(after_plan["done"])

    if done:
        return {"action": "completed", "before_total": before_total, "after_total": after_total}
    if after_total <= before_total:
        raise RuntimeError(
            f"Circuit breaker tripped: 0 new shards uploaded in this wave ({before_total} -> {after_total})."
        )
    if max_waves <= 1:
        return {"action": "budget_exhausted", "before_total": before_total, "after_total": after_total}

    next_waves = str(max_waves - 1)
    payload = {
        "ref": "main",
        "inputs": {
            "stage_mode": stage_mode,
            "batch_start": "",
            "shards_per_job": str(shards_per_job),
            "auto_continue": True,
            "max_waves": next_waves,
        },
    }
    url = f"{github_api_url.rstrip('/')}/repos/{github_repo}/actions/workflows/{workflow_file}/dispatches"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {gh_token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
        },
    )
    open_fn = opener or urllib.request.urlopen
    try:
        with open_fn(req) as resp:
            status = getattr(resp, "status", 204)
            return {
                "action": "dispatched",
                "http_status": status,
                "remaining_max_waves": next_waves,
                "before_total": before_total,
                "after_total": after_total,
                "next_stage": after_plan["stage"],
            }
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Failed to dispatch next wave: HTTP {exc.code} {body}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan next shard-building wave from HF Hub state.")
    parser.add_argument("--repo-id", type=str, default="DoctorJhatka/unrealistic-alpha-60b")
    parser.add_argument("--stage-mode", choices=["auto", "stage1", "stage2"], default="auto")
    parser.add_argument("--shards-per-job", type=int, default=7)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--batch-start", type=str, default="", help="Optional manual shard start floor (blank=auto).")
    parser.add_argument("--github-output", type=Path, default=None)
    parser.add_argument("--enqueue-after-before-total", type=int, default=None, help="Verify >0 shards added and dispatch next wave.")
    parser.add_argument("--max-waves", type=int, default=10)
    args = parser.parse_args()

    if args.enqueue_after_before_total is not None:
        result = dispatch_next_wave_if_needed(
            repo_id=args.repo_id,
            before_total=args.enqueue_after_before_total,
            stage_mode=args.stage_mode,
            shards_per_job=args.shards_per_job,
            max_workers=args.max_workers,
            max_waves=args.max_waves,
            github_repo=os.environ["GITHUB_REPOSITORY"],
            gh_token=os.environ["GH_TOKEN"],
            github_api_url=os.environ.get("GITHUB_API_URL", "https://api.github.com"),
        )
        print(json.dumps(result, indent=2))
        return

    min_shard = int(args.batch_start) if args.batch_start.strip() else None
    plan = plan_hf_queue_wave(
        repo_id=args.repo_id,
        stage_mode=args.stage_mode,
        shards_per_job=args.shards_per_job,
        max_workers=args.max_workers,
        min_shard_override=min_shard,
    )
    print(json.dumps(plan, indent=2))

    if args.github_output is not None:
        lines = [
            f"done={'true' if plan['done'] else 'false'}",
            f"stage={plan['stage']}",
            f"stage1_existing={plan['stage1_existing']}",
            f"stage2_existing={plan['stage2_existing']}",
            f"total_existing_all={plan['total_existing_all']}",
            f"matrix_json={plan['matrix_json']}",
        ]
        with args.github_output.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
