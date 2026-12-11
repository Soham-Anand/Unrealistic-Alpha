"""8.5-hour Kaggle TPU v5e-8 auto-resume launcher with shard chunking & HF branch pushes."""

from __future__ import annotations

import argparse
import copy
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_STEP_RE = re.compile(r"step[-_]?(\d+)")
_BRACE_RE = re.compile(r"\{(\d+)\.\.(\d+)\}")


@dataclass(frozen=True)
class ShardChunk:
    """Contiguous shard slice mapped to a global training-step range."""

    index: int
    start_step: int
    end_step: int
    urls: tuple[str, ...]
    data_seed: int


def parse_checkpoint_step(path: Path) -> int | None:
    """Extract numeric training step from a Levanter checkpoint directory name."""
    match = _STEP_RE.search(path.name)
    return int(match.group(1)) if match else None


def should_push_branch(step: int, dense_until_tokens: int = 10_000_000_000, tokens_per_step: int = 524_288) -> bool:
    """Save weight branches every 500 steps for the first 10B tokens, then every 2,500 steps."""
    if step <= 0:
        return False
    dense_step_limit = dense_until_tokens // tokens_per_step  # ~19,073 steps
    if step <= dense_step_limit:
        return step % 500 == 0
    return step % 2500 == 0


def find_checkpoints(checkpoint_dir: Path) -> list[tuple[int, Path]]:
    """Return sorted (step, path) pairs for existing local checkpoints."""
    if not checkpoint_dir.exists():
        return []
    found: list[tuple[int, Path]] = []
    for entry in checkpoint_dir.iterdir():
        if not entry.is_dir():
            continue
        step = parse_checkpoint_step(entry)
        if step is not None:
            found.append((step, entry))
    found.sort(key=lambda item: item[0])
    return found


def current_resume_state_step(checkpoint_dir: Path) -> int:
    """Return the next ``state.step`` integer matching Levanter's latest local checkpoint."""
    ckpts = find_checkpoints(checkpoint_dir)
    if not ckpts:
        return 0
    return ckpts[-1][0] + 1


def expand_url_braces(url: str) -> list[str]:
    """Expand bash-style zero-padded integer ranges like ``{00000..00224}`` in URLs."""
    match = _BRACE_RE.search(url)
    if not match:
        return [url]
    start_s, end_s = match.group(1), match.group(2)
    start_i, end_i = int(start_s), int(end_s)
    width = len(start_s)
    step = 1 if end_i >= start_i else -1
    prefix, suffix = url[: match.start()], url[match.end() :]
    expanded: list[str] = []
    for val in range(start_i, end_i + step, step):
        token = f"{val:0{width}d}"
        expanded.extend(expand_url_braces(f"{prefix}{token}{suffix}"))
    return expanded


def compute_chunk_plan(
    train_urls: list[str],
    total_train_steps: int,
    shards_per_chunk: int = 0,
    base_seed: int = 42,
) -> list[ShardChunk]:
    """Partition expanded shard URLs into bounded-disk training chunks."""
    expanded: list[str] = []
    for url in train_urls:
        expanded.extend(expand_url_braces(url))

    if not expanded:
        raise ValueError("train_urls expanded to 0 shards.")
    if total_train_steps <= 0:
        raise ValueError(f"total_train_steps must be positive, got {total_train_steps}")

    if shards_per_chunk <= 0 or len(expanded) <= shards_per_chunk:
        return [
            ShardChunk(
                index=0,
                start_step=0,
                end_step=total_train_steps,
                urls=tuple(expanded),
                data_seed=base_seed,
            )
        ]

    slices = [tuple(expanded[i : i + shards_per_chunk]) for i in range(0, len(expanded), shards_per_chunk)]
    num_chunks = len(slices)
    chunks: list[ShardChunk] = []
    for idx, url_slice in enumerate(slices):
        start_step = (idx * total_train_steps) // num_chunks
        end_step = ((idx + 1) * total_train_steps) // num_chunks
        chunks.append(
            ShardChunk(
                index=idx,
                start_step=start_step,
                end_step=end_step,
                urls=url_slice,
                data_seed=base_seed + idx,
            )
        )
    return chunks


def select_active_chunk(chunks: list[ShardChunk], next_state_step: int) -> ShardChunk | None:
    """Return the chunk owning ``next_state_step``, or ``None`` once training is complete."""
    for chunk in chunks:
        if chunk.start_step <= next_state_step < chunk.end_step:
            return chunk
    return None


def write_chunk_config(
    base_cfg: dict[str, Any],
    chunk: ShardChunk,
    chunk_cache_dir: Path,
    out_path: Path,
) -> Path:
    """Write a chunk-scoped Levanter YAML config preserving exact optimizer/trainer settings."""
    cfg = copy.deepcopy(base_cfg)
    cfg["data"]["cache_dir"] = str(chunk_cache_dir)
    cfg["data"]["components"]["main"]["source"]["train_urls"] = list(chunk.urls)
    cfg["data_seed"] = chunk.data_seed
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_path


def prune_old_checkpoints(checkpoint_dir: Path, keep_last: int = 2, protected_paths: set[Path] | None = None) -> list[Path]:
    """Delete older local checkpoints beyond keep_last to respect Kaggle's 20 GB disk cap."""
    protected = protected_paths or set()
    ckpts = find_checkpoints(checkpoint_dir)
    if len(ckpts) <= keep_last:
        return []

    removed: list[Path] = []
    for _, path in ckpts[:-keep_last]:
        if path in protected:
            continue
        shutil.rmtree(path, ignore_errors=True)
        removed.append(path)
    return removed


def pull_latest_branch_from_hub(repo_id: str, stage: str, checkpoint_dir: Path) -> str | None:
    """If local checkpoint_dir is empty, pull the newest stage branch from HF Hub to resume."""
    if find_checkpoints(checkpoint_dir):
        return None

    from huggingface_hub import HfApi, snapshot_download

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    refs = api.list_repo_refs(repo_id=repo_id, repo_type="model")
    prefix = f"{stage}-step-"
    candidates: list[tuple[int, str]] = []
    for branch in refs.branches:
        if branch.name.startswith(prefix):
            try:
                step = int(branch.name[len(prefix) :])
                candidates.append((step, branch.name))
            except ValueError:
                continue

    if not candidates:
        return None

    step, latest_branch = max(candidates, key=lambda item: item[0])
    target_dir = checkpoint_dir / f"step-{step}"
    target_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        revision=latest_branch,
        local_dir=str(target_dir),
        token=os.environ.get("HF_TOKEN"),
    )
    print(f"[resume] Downloaded {latest_branch} -> {target_dir}")
    return latest_branch


def _is_checkpoint_complete(ckpt_path: Path, is_final: bool = False, min_age_seconds: float = 45.0) -> bool:
    """Ensure a checkpoint folder is finished writing before background HF upload."""
    if not ckpt_path.exists() or not ckpt_path.is_dir():
        return False
    for child in ckpt_path.rglob("*"):
        if ".tmp" in child.name or child.name.endswith(".partial"):
            return False
    if is_final:
        return True
    try:
        age = time.time() - ckpt_path.stat().st_mtime
        return age >= min_age_seconds
    except OSError:
        return False


def push_checkpoint_branch(repo_id: str, branch_name: str, ckpt_path: Path, max_attempts: int = 3) -> str:
    """Create HF Hub branch if needed and upload checkpoint folder with transient retry."""
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    for attempt in range(max_attempts):
        try:
            api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
            api.create_branch(repo_id=repo_id, branch=branch_name, repo_type="model", exist_ok=True)
            api.upload_folder(
                folder_path=str(ckpt_path),
                repo_id=repo_id,
                repo_type="model",
                revision=branch_name,
                commit_message=f"Checkpoint {branch_name}",
            )
            return branch_name
        except Exception:
            if attempt == max_attempts - 1:
                raise
            time.sleep(5.0 * (attempt + 1))
    return branch_name


def push_logs_branch(repo_id: str, stage: str, log_dir: Path) -> str | None:
    """Upload TensorBoard event logs to a stage logs branch on HF Hub."""
    if not log_dir.exists() or not any(log_dir.rglob("events.out.tfevents*")):
        return None
    branch_name = f"logs-{stage}"
    return push_checkpoint_branch(repo_id=repo_id, branch_name=branch_name, ckpt_path=log_dir)


def preflight_check(config_path: Path, hf_model_repo: str | None = None) -> None:
    """Validate config, HF credentials, and Levanter entrypoint before launching training."""
    if not config_path.exists():
        raise FileNotFoundError(f"[preflight] Config file not found: {config_path}")

    if hf_model_repo and not os.environ.get("HF_TOKEN"):
        raise RuntimeError(
            "[preflight] HF_TOKEN is not set in environment. "
            "Toggle HF_TOKEN ON in Kaggle Add-ons -> Secrets."
        )

    import importlib.util

    if importlib.util.find_spec("levanter.main.train_lm") is None:
        raise RuntimeError(
            "[preflight] 'levanter.main.train_lm' is not installed. "
            "Run: pip install -e '.[tpu]'"
        )


def build_levanter_command(
    config_path: Path,
    checkpoint_dir: Path,
    init_model_checkpoint: Path | None = None,
    extra_args: list[str] | None = None,
    *,
    stop_after_step: int | None = None,
    deadline_epoch: float | None = None,
) -> list[str]:
    """Construct the training command using ``levanter_session`` when limits are specified."""
    module = (
        "unrealistic_alpha.levanter_session"
        if (stop_after_step is not None or deadline_epoch is not None)
        else "levanter.main.train_lm"
    )
    cmd = [
        sys.executable,
        "-m",
        module,
        "--config_path",
        str(config_path),
        "--trainer.checkpointer.base_path",
        str(checkpoint_dir),
    ]
    if stop_after_step is not None:
        cmd.extend(["--stop-after-step", str(stop_after_step)])
    if deadline_epoch is not None:
        cmd.extend(["--deadline-epoch", f"{deadline_epoch:.3f}"])
    if init_model_checkpoint is not None:
        cmd.extend(["--initialize_model_from_checkpoint_path", str(init_model_checkpoint)])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def _harvest_uploads(in_flight: dict[Future[str], tuple[int, Path]], uploaded_steps: set[int]) -> None:
    done_futures = [f for f in in_flight if f.done()]
    for fut in done_futures:
        step, _ = in_flight.pop(fut)
        try:
            branch = fut.result()
            uploaded_steps.add(step)
            print(f"[hub] Pushed checkpoint branch {branch}", flush=True)
        except Exception as exc:
            print(f"[hub] Failed upload for step {step}: {exc}", file=sys.stderr, flush=True)


def _run_monitored_process(
    cmd: list[str],
    *,
    checkpoint_dir: Path,
    stage: str,
    hf_model_repo: str | None,
    deadline_monotonic: float,
    poll_interval_seconds: float,
    tokens_per_step: int,
    keep_local: int,
    uploaded_steps: set[int],
    sigkill_grace_seconds: float = 300.0,
) -> int:
    """Monitor one ``levanter_session`` subprocess with background HF sync and hard timeout guard."""
    print("[runner] Launching:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd)
    in_flight: dict[Future[str], tuple[int, Path]] = {}
    hard_sigterm_sent_at: float | None = None

    def _handle_external_signal(signum: int, _frame: object) -> None:
        nonlocal hard_sigterm_sent_at
        if proc.poll() is None and hard_sigterm_sent_at is None:
            print(f"[runner] Received signal {signum}; forwarding SIGTERM for graceful checkpoint.", flush=True)
            proc.send_signal(signal.SIGTERM)
            hard_sigterm_sent_at = time.monotonic()

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _handle_external_signal)

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            try:
                while True:
                    ret = proc.poll()
                    now = time.monotonic()

                    # Backup guard in case Levanter was stuck in pre-training cache build past deadline.
                    if ret is None and now >= deadline_monotonic + sigkill_grace_seconds:
                        if hard_sigterm_sent_at is None:
                            print("[runner] Past grace deadline; sending SIGTERM to subprocess.", flush=True)
                            proc.send_signal(signal.SIGTERM)
                            hard_sigterm_sent_at = now
                        elif now - hard_sigterm_sent_at >= 60.0:
                            print("[runner] Subprocess unresponsive after SIGTERM; forcing kill.", file=sys.stderr)
                            proc.kill()

                    _harvest_uploads(in_flight, uploaded_steps)

                    ckpts = find_checkpoints(checkpoint_dir)
                    latest_step = ckpts[-1][0] if ckpts else None
                    for step, path in ckpts:
                        if step in uploaded_steps or any(s == step for _, (s, _) in in_flight.items()):
                            continue
                        is_final = ret is not None and step == latest_step
                        if not _is_checkpoint_complete(path, is_final=is_final):
                            continue
                        if hf_model_repo and (should_push_branch(step, tokens_per_step=tokens_per_step) or is_final):
                            branch_name = f"{stage}-step-{step:07d}"
                            fut = pool.submit(push_checkpoint_branch, hf_model_repo, branch_name, path)
                            in_flight[fut] = (step, path)

                    protected = {p for _, p in in_flight.values()}
                    prune_old_checkpoints(checkpoint_dir, keep_last=keep_local, protected_paths=protected)

                    if ret is not None and not in_flight:
                        if ret != 0:
                            print(
                                f"[runner] Levanter exited with non-zero code {ret}. "
                                f"Check stderr above for CLI/config/TPU details.",
                                file=sys.stderr,
                            )
                        return ret

                    time.sleep(poll_interval_seconds)
            except KeyboardInterrupt:
                print("[runner] Interrupted; requesting graceful checkpoint from subprocess...", file=sys.stderr)
                if proc.poll() is None:
                    proc.send_signal(signal.SIGTERM)
                    try:
                        proc.wait(timeout=180)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                ckpts = find_checkpoints(checkpoint_dir)
                if hf_model_repo and ckpts:
                    last_step, last_path = ckpts[-1]
                    if last_step not in uploaded_steps:
                        try:
                            branch = push_checkpoint_branch(hf_model_repo, f"{stage}-step-{last_step:07d}", last_path)
                            uploaded_steps.add(last_step)
                            print(f"[hub] Emergency-pushed checkpoint branch {branch}")
                        except Exception as exc:
                            print(f"[hub] Emergency upload failed for step {last_step}: {exc}", file=sys.stderr)
                return 130
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)


def _disk_free_gb(path: Path) -> float:
    probe = path if path.exists() else path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free / (1024**3)


def run_with_auto_resume(
    config_path: Path,
    checkpoint_dir: Path,
    stage: str = "stage1",
    hf_model_repo: str | None = None,
    init_from_stage: str | None = None,
    max_runtime_minutes: float = 510.0,  # 8h 30m before Kaggle's 9h hard stop
    poll_interval_seconds: float = 30.0,
    tokens_per_step: int = 524_288,
    keep_local: int = 2,
    extra_args: list[str] | None = None,
    dry_run: bool = False,
    *,
    cache_dir: Path | None = None,
    shards_per_chunk: int = 0,
    min_chunk_margin_minutes: float = 15.0,
) -> int:
    """Launch Levanter across bounded-disk shard chunks with graceful deadline exit & HF sync."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    uploaded_steps: set[int] = set()
    init_model_checkpoint: Path | None = None
    init_dir: Path | None = None

    if not dry_run:
        preflight_check(config_path, hf_model_repo=hf_model_repo)
        if hf_model_repo:
            try:
                pulled = pull_latest_branch_from_hub(hf_model_repo, stage=stage, checkpoint_dir=checkpoint_dir)
                if pulled:
                    existing = find_checkpoints(checkpoint_dir)
                    if existing:
                        uploaded_steps.add(existing[-1][0])
            except Exception as exc:
                print(
                    f"[resume] Warning: could not check/pull HF branches from {hf_model_repo}: {exc}",
                    file=sys.stderr,
                )
            if init_from_stage and not find_checkpoints(checkpoint_dir):
                init_dir = checkpoint_dir / f"_init_from_{init_from_stage}"
                try:
                    branch = pull_latest_branch_from_hub(hf_model_repo, stage=init_from_stage, checkpoint_dir=init_dir)
                    init_ckpts = find_checkpoints(init_dir)
                    if branch and init_ckpts:
                        init_model_checkpoint = init_ckpts[-1][1]
                        print(f"[init] Initializing {stage} weights from {branch} -> {init_model_checkpoint}")
                except Exception as exc:
                    raise RuntimeError(
                        f"[init] Failed to pull {init_from_stage} weights from {hf_model_repo}: {exc}"
                    ) from exc

    base_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    total_train_steps = int(base_cfg["trainer"]["num_train_steps"])
    base_seed = int(base_cfg["trainer"].get("seed", 42))
    train_urls = list(base_cfg["data"]["components"]["main"]["source"]["train_urls"])
    cache_root = cache_dir if cache_dir is not None else Path(base_cfg["data"]["cache_dir"])

    chunks = compute_chunk_plan(
        train_urls=train_urls,
        total_train_steps=total_train_steps,
        shards_per_chunk=shards_per_chunk,
        base_seed=base_seed,
    )

    if dry_run:
        next_step = current_resume_state_step(checkpoint_dir)
        active = select_active_chunk(chunks, next_step) or chunks[0]
        cmd = build_levanter_command(
            config_path=config_path,
            checkpoint_dir=checkpoint_dir,
            init_model_checkpoint=init_model_checkpoint,
            extra_args=extra_args,
            stop_after_step=active.end_step,
            deadline_epoch=time.time() + max_runtime_minutes * 60.0,
        )
        print(f"DRY RUN ({len(chunks)} chunks):", " ".join(cmd))
        return 0

    if shards_per_chunk > 0 and cache_root.exists():
        # Clean leftover cache dirs from any prior crashed session before starting.
        shutil.rmtree(cache_root, ignore_errors=True)

    budget_seconds = max_runtime_minutes * 60.0
    deadline_monotonic = time.monotonic() + budget_seconds
    deadline_epoch = time.time() + budget_seconds
    chunks_run = 0

    while True:
        next_step = current_resume_state_step(checkpoint_dir)
        active_chunk = select_active_chunk(chunks, next_step)
        if active_chunk is None:
            print(f"[runner] Stage {stage} complete! Reached state.step={next_step} (target={total_train_steps}).")
            return 0

        remaining_minutes = (deadline_monotonic - time.monotonic()) / 60.0
        if chunks_run > 0 and remaining_minutes < min_chunk_margin_minutes:
            print(
                f"[runner] Only {remaining_minutes:.1f}m remaining (< {min_chunk_margin_minutes:.0f}m margin); "
                "exiting cleanly for next scheduled session."
            )
            return 0

        if len(chunks) == 1:
            chunk_cfg_path = config_path
            chunk_cache_dir = cache_root
            stop_step: int | None = None
        else:
            chunk_cache_dir = cache_root / f"chunk_{active_chunk.index:03d}"
            chunk_cfg_path = cache_root / f"chunk_{active_chunk.index:03d}.yaml"
            shutil.rmtree(chunk_cache_dir, ignore_errors=True)
            write_chunk_config(base_cfg, active_chunk, chunk_cache_dir, chunk_cfg_path)
            stop_step = active_chunk.end_step

        print(
            f"[runner] Chunk {active_chunk.index + 1}/{len(chunks)} | shards={len(active_chunk.urls)} | "
            f"steps=[{next_step}..{active_chunk.end_step}) | remaining={remaining_minutes:.1f}m | "
            f"ckpt_free={_disk_free_gb(checkpoint_dir):.2f}GB | cache_free={_disk_free_gb(cache_root):.2f}GB",
            flush=True,
        )

        # Once stage has saved its own checkpoint, switch strictly to full-state resume.
        active_init = init_model_checkpoint if not find_checkpoints(checkpoint_dir) else None
        cmd = build_levanter_command(
            config_path=chunk_cfg_path,
            checkpoint_dir=checkpoint_dir,
            init_model_checkpoint=active_init,
            extra_args=extra_args,
            stop_after_step=stop_step if stop_step is not None else total_train_steps,
            deadline_epoch=deadline_epoch,
        )

        try:
            ret = _run_monitored_process(
                cmd,
                checkpoint_dir=checkpoint_dir,
                stage=stage,
                hf_model_repo=hf_model_repo,
                deadline_monotonic=deadline_monotonic,
                poll_interval_seconds=poll_interval_seconds,
                tokens_per_step=tokens_per_step,
                keep_local=keep_local,
                uploaded_steps=uploaded_steps,
            )
        finally:
            if len(chunks) > 1:
                shutil.rmtree(chunk_cache_dir, ignore_errors=True)
                if chunk_cfg_path.exists():
                    chunk_cfg_path.unlink(missing_ok=True)
            if init_dir is not None and init_dir.exists() and find_checkpoints(checkpoint_dir):
                shutil.rmtree(init_dir, ignore_errors=True)

        chunks_run += 1
        if ret != 0:
            return ret

        updated_next_step = current_resume_state_step(checkpoint_dir)
        if updated_next_step < active_chunk.end_step:
            print(
                f"[runner] Chunk paused cleanly at state.step={updated_next_step} (< {active_chunk.end_step}); "
                "session budget finished."
            )
            return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="8.5-hour auto-resume TPU runner for Unrealistic-Alpha.")
    parser.add_argument("--config", type=Path, required=True, help="Levanter YAML config path.")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--cache-dir", type=Path, default=None, help="Cache dir root (use /tmp on Kaggle).")
    parser.add_argument("--stage", choices=["stage1", "stage2", "stage3"], default="stage1")
    parser.add_argument("--hf-model-repo", type=str, default=None, help="HF model repo for branch sync.")
    parser.add_argument(
        "--init-from-stage",
        choices=["stage1", "stage2"],
        default=None,
        help="Optional prior stage whose latest HF weights initialize a fresh stage (e.g. stage1 -> stage2).",
    )
    parser.add_argument("--max-runtime-minutes", type=float, default=510.0)
    parser.add_argument("--poll-interval-seconds", type=float, default=30.0)
    parser.add_argument("--tokens-per-step", type=int, default=524_288)
    parser.add_argument("--keep-local", type=int, default=2)
    parser.add_argument("--shards-per-chunk", type=int, default=0, help="Split train_urls into bounded-disk chunks.")
    parser.add_argument("--min-chunk-margin-minutes", type=float, default=15.0)
    parser.add_argument("--dry-run", action="store_true")
    args, unknown = parser.parse_known_args()

    code = run_with_auto_resume(
        config_path=args.config,
        checkpoint_dir=args.checkpoint_dir,
        stage=args.stage,
        hf_model_repo=args.hf_model_repo,
        init_from_stage=args.init_from_stage,
        max_runtime_minutes=args.max_runtime_minutes,
        poll_interval_seconds=args.poll_interval_seconds,
        tokens_per_step=args.tokens_per_step,
        keep_local=args.keep_local,
        extra_args=unknown,
        dry_run=args.dry_run,
        cache_dir=args.cache_dir,
        shards_per_chunk=args.shards_per_chunk,
        min_chunk_margin_minutes=args.min_chunk_margin_minutes,
    )
    raise SystemExit(code)


if __name__ == "__main__":
    main()
