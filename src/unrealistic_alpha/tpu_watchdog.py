"""Continuous self-chaining GitHub Actions watchdog for Kaggle TPU v5e-8 training."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

STAGE_DEFAULT_TARGET_STEPS: dict[str, int] = {
    "stage1": 171_660,
    "stage2": 19_072,
}
TOKENS_PER_STEP = 524_288


def normalize_kaggle_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Route ``KGAT_*`` tokens in ``KAGGLE_KEY`` to ``KAGGLE_API_TOKEN`` for Kaggle CLI 2.x."""
    resolved = dict(os.environ if env is None else env)
    key = resolved.get("KAGGLE_KEY", "")
    if key.startswith("KGAT_"):
        resolved["KAGGLE_API_TOKEN"] = key
        resolved.pop("KAGGLE_KEY", None)
        resolved.pop("KAGGLE_USERNAME", None)
    return resolved


def classify_kaggle_status(status_output: str) -> str:
    """Normalize ``kaggle kernels status`` output into a canonical state token."""
    upper = status_output.upper()
    for state in ("RUNNING", "QUEUED", "COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"):
        if state in upper:
            return state
    return "UNKNOWN"


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    return val, pos


def _iter_proto_fields(buf: bytes):
    pos = 0
    n = len(buf)
    while pos < n:
        tag_wire, pos = _read_varint(buf, pos)
        field_num, wire = tag_wire >> 3, tag_wire & 7
        if wire == 0:
            val, pos = _read_varint(buf, pos)
            yield field_num, val
        elif wire == 1:
            if pos + 8 > n:
                break
            yield field_num, struct.unpack_from("<d", buf, pos)[0]
            pos += 8
        elif wire == 2:
            ln, pos = _read_varint(buf, pos)
            if pos + ln > n:
                break
            yield field_num, buf[pos : pos + ln]
            pos += ln
        elif wire == 5:
            if pos + 4 > n:
                break
            yield field_num, struct.unpack_from("<f", buf, pos)[0]
            pos += 4
        else:
            break


def parse_tfevents_scalars(raw: bytes, tags: set[str] | None = None) -> dict[str, list[tuple[int, float]]]:
    """Extract scalar ``(step, value)`` series from a raw TensorBoard ``tfevents`` payload."""
    scalars: dict[str, list[tuple[int, float]]] = {}
    pos = 0
    n = len(raw)
    while pos + 16 <= n:
        length = struct.unpack_from("<Q", raw, pos)[0]
        end = pos + 12 + length
        if end + 4 > n:
            break
        rec = raw[pos + 12 : end]
        pos = end + 4
        step: int | None = None
        for fnum, fval in _iter_proto_fields(rec):
            if fnum == 2 and isinstance(fval, int):
                step = fval
            elif fnum == 5 and isinstance(fval, bytes):
                for sfnum, sfval in _iter_proto_fields(fval):
                    if sfnum == 1 and isinstance(sfval, bytes):
                        tag_name: str | None = None
                        s_val: float | None = None
                        for vfnum, vfval in _iter_proto_fields(sfval):
                            if vfnum == 1 and isinstance(vfval, bytes):
                                tag_name = vfval.decode("utf-8", errors="replace")
                            elif vfnum == 2 and isinstance(vfval, float):
                                s_val = vfval
                        if tag_name and s_val is not None and step is not None:
                            if tags is None or tag_name in tags:
                                scalars.setdefault(tag_name, []).append((step, s_val))
    return scalars


def query_kaggle_status(kernel_id: str, *, env: dict[str, str] | None = None) -> tuple[str, str]:
    """Run ``kaggle kernels status`` and return ``(canonical_state, raw_output)``."""
    resolved_env = normalize_kaggle_env(env)
    proc = subprocess.run(
        ["kaggle", "kernels", "status", kernel_id],
        env=resolved_env,
        capture_output=True,
        text=True,
    )
    out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    if proc.returncode != 0:
        raise RuntimeError(f"kaggle kernels status failed (exit {proc.returncode}): {out}")
    state = classify_kaggle_status(out)
    if state == "UNKNOWN":
        raise RuntimeError(f"Unexpected Kaggle kernel status output: {out}")
    return state, out


def push_kaggle_kernel(
    *,
    kernel_id: str,
    notebook_path: Path,
    stage: str = "stage1",
    env: dict[str, str] | None = None,
) -> str:
    """Stage notebook with target ``STAGE_MODE`` and push a TPU v5e-8 run to Kaggle."""
    resolved_env = normalize_kaggle_env(env)
    src_text = notebook_path.read_text(encoding="utf-8")
    if stage != "stage1":
        src_text = src_text.replace('STAGE_MODE = \\"stage1\\"', f'STAGE_MODE = \\"{stage}\\"', 1)

    with tempfile.TemporaryDirectory() as td:
        stage_dir = Path(td)
        staged_nb = stage_dir / notebook_path.name
        staged_nb.write_text(src_text, encoding="utf-8")
        meta = {
            "id": kernel_id,
            "title": kernel_id.split("/")[-1],
            "code_file": notebook_path.name,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": False,
            "enable_tpu": True,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
        }
        (stage_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        proc = subprocess.run(
            ["kaggle", "kernels", "push", "-p", str(stage_dir), "--accelerator", "TpuV5E8"],
            env=resolved_env,
            capture_output=True,
            text=True,
        )
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        if proc.returncode != 0:
            raise RuntimeError(f"kaggle kernels push failed (exit {proc.returncode}): {out}")
        return out


def fetch_hf_stage_progress(
    *,
    repo_id: str,
    stage: str,
    target_step: int,
    token: str | None = None,
    api: Any | None = None,
    fetch_tb: bool = False,
) -> dict[str, Any]:
    """Query HF Hub stage branches and optional TensorBoard event scalars."""
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=token or os.environ.get("HF_TOKEN"))

    refs = api.list_repo_refs(repo_id, repo_type="model")
    prefix = f"{stage}-step-"
    steps: list[int] = []
    for branch in refs.branches:
        if branch.name.startswith(prefix):
            try:
                steps.append(int(branch.name[len(prefix) :]))
            except ValueError:
                continue

    latest_step = max(steps) if steps else -1
    completed_steps = latest_step + 1 if latest_step >= 0 else 0
    total_steps = target_step + 1
    pct = min(100.0, (completed_steps / max(1, total_steps)) * 100.0)
    tokens_b = (completed_steps * TOKENS_PER_STEP) / 1e9
    target_tokens_b = (total_steps * TOKENS_PER_STEP) / 1e9

    telemetry: dict[str, float] = {}
    if fetch_tb and any(b.name == f"logs-{stage}" for b in refs.branches):
        try:
            tree = list(api.list_repo_tree(repo_id, revision=f"logs-{stage}", recursive=True))
            ev_entries = []
            for f in tree:
                rel = getattr(f, "path", None) or getattr(f, "rfilename", "")
                if "events.out.tfevents" in rel:
                    ev_entries.append((Path(rel).name, getattr(f, "size", 0) or 0, rel))
            if ev_entries:
                latest_ev = max(ev_entries)[2]
                local_ev = api.hf_hub_download(repo_id=repo_id, filename=latest_ev, revision=f"logs-{stage}")
                scalars = parse_tfevents_scalars(
                    Path(local_ev).read_bytes(),
                    tags={"train/loss", "eval/loss", "eval/bpb", "throughput/tokens_per_second"},
                )
                for key, metric_key in (
                    ("train/loss", "train_loss"),
                    ("eval/loss", "eval_loss"),
                    ("eval/bpb", "eval_bpb"),
                    ("throughput/tokens_per_second", "tokens_per_sec"),
                ):
                    if scalars.get(key):
                        telemetry[metric_key] = float(scalars[key][-1][1])
        except Exception:
            pass

    return {
        "stage": stage,
        "latest_step": latest_step,
        "target_step": target_step,
        "completed_steps": completed_steps,
        "pct": pct,
        "tokens_b": tokens_b,
        "target_tokens_b": target_tokens_b,
        "branch_count": len(steps),
        **telemetry,
    }


def resolve_target_stage_and_step(
    *,
    stage_mode: str,
    target_step_override: int | None,
    hf_repo: str,
    token: str | None = None,
    api: Any | None = None,
) -> tuple[str, int]:
    """Resolve ``stage`` and 0-indexed ``target_step``, supporting ``stage='auto'``."""
    if stage_mode in ("stage1", "stage2"):
        default_target = STAGE_DEFAULT_TARGET_STEPS[stage_mode]
        return stage_mode, target_step_override if target_step_override is not None else default_target

    s1_info = fetch_hf_stage_progress(
        repo_id=hf_repo,
        stage="stage1",
        target_step=STAGE_DEFAULT_TARGET_STEPS["stage1"],
        token=token,
        api=api,
        fetch_tb=False,
    )
    if s1_info["latest_step"] < STAGE_DEFAULT_TARGET_STEPS["stage1"]:
        return "stage1", STAGE_DEFAULT_TARGET_STEPS["stage1"]
    return "stage2", STAGE_DEFAULT_TARGET_STEPS["stage2"]


def dispatch_next_watchdog_wave(
    *,
    github_repo: str,
    gh_token: str,
    workflow_file: str = "renew_tpu.yml",
    kernel_id: str,
    stage: str,
    target_step: int,
    watch_mode: str,
    max_waves: int,
    max_watch_minutes: float,
    poll_interval_seconds: float,
    github_api_url: str = "https://api.github.com",
    opener: Any | None = None,
) -> dict[str, Any]:
    """Trigger the next continuous watcher wave via GitHub Actions ``workflow_dispatch``."""
    import urllib.error
    import urllib.request

    if max_waves <= 1:
        return {"action": "budget_exhausted", "remaining_max_waves": 0}

    next_waves = str(max_waves - 1)
    payload = {
        "ref": "main",
        "inputs": {
            "kernel_id": kernel_id,
            "stage": stage,
            "target_step": "" if stage == "auto" else str(target_step),
            "watch_mode": watch_mode,
            "auto_chain": True,
            "max_waves": next_waves,
            "max_watch_minutes": str(int(max_watch_minutes)),
            "poll_interval_seconds": str(int(poll_interval_seconds)),
            "force_retry_after_error": False,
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
            return {
                "action": "dispatched",
                "http_status": getattr(resp, "status", 204),
                "remaining_max_waves": int(next_waves),
            }
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Failed to dispatch next watchdog wave: HTTP {exc.code} {body}") from exc


def format_step_summary_markdown(
    *,
    kernel_id: str,
    kaggle_state: str,
    action: str,
    progress: dict[str, Any],
    pushed_sessions: int,
    elapsed_minutes: float,
    chain_result: dict[str, Any] | None = None,
) -> str:
    """Render a clean Markdown telemetry dashboard for ``$GITHUB_STEP_SUMMARY``."""
    lines = [
        f"## Unrealistic-Alpha 450M TPU Watchdog (`{progress['stage']}`)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| **Kaggle Kernel** | `{kernel_id}` (`{kaggle_state}`) |",
        f"| **Action** | `{action}` |",
        f"| **Latest HF Step** | `{progress['latest_step']:,}` / `{progress['target_step']:,}` (**{progress['pct']:.2f}%**) |",
        f"| **Tokens Trained** | `{progress['tokens_b']:.2f}B` / `{progress['target_tokens_b']:.2f}B` |",
        f"| **Sessions Pushed (this wave)** | `{pushed_sessions}` |",
        f"| **Watch Duration** | `{elapsed_minutes:.1f} min` |",
    ]
    if "train_loss" in progress:
        lines.append(f"| **Latest `train/loss`** | `{progress['train_loss']:.4f}` |")
    if "eval_loss" in progress:
        lines.append(f"| **Latest `eval/loss`** | `{progress['eval_loss']:.4f}` |")
    if "tokens_per_sec" in progress:
        lines.append(f"| **Throughput** | `{progress['tokens_per_sec']:,.0f} tok/s` |")
    if chain_result:
        lines.append(f"| **Next Watcher Wave** | `{chain_result}` |")
    return "\n".join(lines) + "\n"


def _write_summary(path: Path | None, markdown: str) -> None:
    if path is None:
        return
    with path.open("a", encoding="utf-8") as fh:
        fh.write(markdown)


def _ts_utc() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%SZ")


def run_watchdog(
    *,
    kernel_id: str,
    hf_repo: str = "DoctorJhatka/unrealistic-alpha-450m",
    notebook_path: Path = Path("notebooks/02_kaggle_tpu_v5e8_train.ipynb"),
    stage_mode: str = "stage1",
    target_step_override: int | None = None,
    watch_mode: str = "continuous",
    auto_chain: bool = True,
    max_waves: int = 30,
    max_watch_minutes: float = 330.0,
    poll_interval_seconds: float = 120.0,
    force_retry_after_error: bool = False,
    github_repo: str | None = None,
    gh_token: str | None = None,
    summary_path: Path | None = None,
    status_fn: Callable[[str], tuple[str, str]] | None = None,
    push_fn: Callable[[str, Path, str], str] | None = None,
    hf_fn: Callable[[str, int, bool], dict[str, Any]] | None = None,
    dispatch_fn: Callable[..., dict[str, Any]] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Keep Kaggle TPU v5e-8 fed across queues, restarts, and 5.5h GitHub Actions waves."""
    stage, target_step = resolve_target_stage_and_step(
        stage_mode=stage_mode,
        target_step_override=target_step_override,
        hf_repo=hf_repo,
    )
    query_status = status_fn or (lambda kid: query_kaggle_status(kid))
    push_kernel = push_fn or (lambda kid, nb, st: push_kaggle_kernel(kernel_id=kid, notebook_path=nb, stage=st))
    fetch_hf = hf_fn or (
        lambda st, tgt, tb: fetch_hf_stage_progress(repo_id=hf_repo, stage=st, target_step=tgt, fetch_tb=tb)
    )
    do_dispatch = dispatch_fn or dispatch_next_watchdog_wave

    start_t = clock()
    deadline_t = start_t + max(0.0, max_watch_minutes) * 60.0
    pushed_sessions = 0
    poll_idx = 0
    consecutive_errors = 0
    last_state: str | None = None
    last_seen_step: int | None = None
    queue_entered_at: float | None = None
    pushed_at: float | None = None
    awaiting_post_push_transition = False
    final_action = "watched"
    chain_result: dict[str, Any] | None = None

    while True:
        poll_idx += 1
        now = clock()
        elapsed_min = (now - start_t) / 60.0

        try:
            kaggle_state, raw_status = query_status(kernel_id)
            progress = fetch_hf(stage, target_step, last_seen_step is None)
            consecutive_errors = 0
        except Exception as exc:
            consecutive_errors += 1
            print(f"[{_ts_utc()}] Transient poll error ({consecutive_errors}/5): {exc}", file=sys.stderr, flush=True)
            if consecutive_errors >= 5 or watch_mode == "once" or clock() >= deadline_t:
                raise
            sleeper(min(poll_interval_seconds, max(1.0, deadline_t - clock())))
            continue

        if awaiting_post_push_transition:
            if kaggle_state in ("QUEUED", "RUNNING"):
                awaiting_post_push_transition = False
            elif kaggle_state == "COMPLETE" and pushed_at is not None and (now - pushed_at) < 300.0:
                kaggle_state = "QUEUED"

        latest_step = int(progress["latest_step"])
        if last_seen_step is not None and latest_step > last_seen_step:
            # Refresh TensorBoard scalars when a new checkpoint branch lands on HF.
            progress = fetch_hf(stage, target_step, True)
            delta_steps = latest_step - last_seen_step
            print(
                f"[{_ts_utc()}] NEW CHECKPOINT: {stage}-step-{latest_step:07d} "
                f"(+{delta_steps} steps | {progress['pct']:.2f}% | {progress['tokens_b']:.2f}B/{progress['target_tokens_b']:.2f}B tok)",
                flush=True,
            )

        if kaggle_state != last_state or latest_step != last_seen_step or poll_idx % 5 == 0:
            if kaggle_state == "QUEUED":
                queue_entered_at = queue_entered_at or now
            elif kaggle_state != "QUEUED":
                queue_entered_at = None
            q_note = (
                f" (queued {(now - queue_entered_at) / 60.0:.1f}m)"
                if kaggle_state == "QUEUED" and queue_entered_at is not None
                else ""
            )
            loss_note = (
                f" | eval_loss={progress['eval_loss']:.4f}" if "eval_loss" in progress else ""
            ) + (f" | train_loss={progress['train_loss']:.4f}" if "train_loss" in progress else "")
            print(
                f"[{_ts_utc()}] poll={poll_idx} elapsed={elapsed_min:.1f}m | state={kaggle_state}{q_note} | "
                f"step={latest_step}/{target_step} ({progress['pct']:.2f}%, {progress['tokens_b']:.2f}B tok){loss_note}",
                flush=True,
            )

        last_state = kaggle_state
        last_seen_step = latest_step

        if latest_step >= target_step:
            final_action = "target_reached"
            print(f"[{_ts_utc()}] Stage {stage} reached target step {latest_step} (>= {target_step})!", flush=True)
            break

        if kaggle_state in ("ERROR", "CANCELLED", "CANCEL_ACKNOWLEDGED"):
            if poll_idx == 1 and force_retry_after_error:
                print(
                    f"[{_ts_utc()}] Bypassing circuit breaker ({kaggle_state}) per manual force_retry_after_error=true.",
                    flush=True,
                )
                kaggle_state = "COMPLETE"
            else:
                final_action = f"circuit_breaker_{kaggle_state.lower()}"
                _write_summary(
                    summary_path,
                    format_step_summary_markdown(
                        kernel_id=kernel_id,
                        kaggle_state=kaggle_state,
                        action=final_action,
                        progress=progress,
                        pushed_sessions=pushed_sessions,
                        elapsed_minutes=elapsed_min,
                    ),
                )
                raise RuntimeError(
                    f"Circuit breaker: Kaggle kernel status is {kaggle_state} ({raw_status}). Inspect logs before renewing."
                )

        if kaggle_state == "COMPLETE":
            print(f"[{_ts_utc()}] Kaggle is COMPLETE & step {latest_step} < {target_step}; pushing next TPU v5e-8 session...", flush=True)
            push_out = push_kernel(kernel_id, notebook_path, stage)
            print(f"[{_ts_utc()}] Push output: {push_out}", flush=True)
            pushed_sessions += 1
            pushed_at = clock()
            awaiting_post_push_transition = True
            last_state = "PUSHED"
            queue_entered_at = pushed_at
            if watch_mode == "once":
                final_action = "pushed_once"
                break
        elif kaggle_state == "RUNNING" and watch_mode == "until_running":
            final_action = "reached_running"
            print(f"[{_ts_utc()}] Kaggle TPU v5e-8 is RUNNING! Exiting cleanly per watch_mode=until_running.", flush=True)
            break
        elif watch_mode == "once":
            final_action = f"active_{kaggle_state.lower()}"
            break

        remaining_sec = deadline_t - clock()
        if remaining_sec <= 0:
            final_action = "watch_window_elapsed"
            break
        sleeper(min(poll_interval_seconds, remaining_sec))

    if final_action == "watch_window_elapsed" and auto_chain and github_repo and gh_token:
        chain_result = do_dispatch(
            github_repo=github_repo,
            gh_token=gh_token,
            kernel_id=kernel_id,
            stage=stage_mode,
            target_step=target_step,
            watch_mode=watch_mode,
            max_waves=max_waves,
            max_watch_minutes=max_watch_minutes,
            poll_interval_seconds=poll_interval_seconds,
        )
        print(f"[{_ts_utc()}] Self-chain dispatch result: {chain_result}", flush=True)

    _write_summary(
        summary_path,
        format_step_summary_markdown(
            kernel_id=kernel_id,
            kaggle_state=last_state or "UNKNOWN",
            action=final_action,
            progress=progress,
            pushed_sessions=pushed_sessions,
            elapsed_minutes=(clock() - start_t) / 60.0,
            chain_result=chain_result,
        ),
    )
    return {
        "action": final_action,
        "kaggle_state": last_state,
        "latest_step": last_seen_step,
        "pushed_sessions": pushed_sessions,
        "chain_result": chain_result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuous Kaggle TPU v5e-8 watchdog for Unrealistic-Alpha.")
    parser.add_argument("--kernel-id", type=str, default="sohamprodigy/ua-tpu-stage1-pretrain")
    parser.add_argument("--hf-repo", type=str, default="DoctorJhatka/unrealistic-alpha-450m")
    parser.add_argument("--notebook-path", type=Path, default=Path("notebooks/02_kaggle_tpu_v5e8_train.ipynb"))
    parser.add_argument("--stage", choices=["auto", "stage1", "stage2"], default="stage1")
    parser.add_argument("--target-step", type=str, default="", help="Optional override for final 0-indexed step.")
    parser.add_argument("--watch-mode", choices=["continuous", "until_running", "once"], default="continuous")
    parser.add_argument("--auto-chain", action="store_true", default=False)
    parser.add_argument("--max-waves", type=int, default=30)
    parser.add_argument("--max-watch-minutes", type=float, default=330.0)
    parser.add_argument("--poll-interval-seconds", type=float, default=120.0)
    parser.add_argument("--force-retry-after-error", action="store_true", default=False)
    parser.add_argument("--github-repo", type=str, default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--summary-path", type=Path, default=None)
    args = parser.parse_args()

    target_override = int(args.target_step.strip()) if args.target_step.strip() else None
    summary = args.summary_path or (Path(os.environ["GITHUB_STEP_SUMMARY"]) if os.environ.get("GITHUB_STEP_SUMMARY") else None)
    run_watchdog(
        kernel_id=args.kernel_id,
        hf_repo=args.hf_repo,
        notebook_path=args.notebook_path,
        stage_mode=args.stage,
        target_step_override=target_override,
        watch_mode=args.watch_mode,
        auto_chain=args.auto_chain,
        max_waves=args.max_waves,
        max_watch_minutes=args.max_watch_minutes,
        poll_interval_seconds=args.poll_interval_seconds,
        force_retry_after_error=args.force_retry_after_error,
        github_repo=args.github_repo or None,
        gh_token=os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN"),
        summary_path=summary,
    )


if __name__ == "__main__":
    main()
