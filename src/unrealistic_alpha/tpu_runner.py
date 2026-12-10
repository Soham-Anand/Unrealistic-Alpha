"""8.5-hour Kaggle TPU v5e-8 auto-resume launcher with background HF Hub branch pushes."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

_STEP_RE = re.compile(r"step[-_]?(\d+)")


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
) -> list[str]:
    """Construct the python -m levanter.main.train_lm command with optional Stage 1->2 weight init."""
    cmd = [
        sys.executable,
        "-m",
        "levanter.main.train_lm",
        "--config_path",
        str(config_path),
        "--trainer.checkpointer.base_path",
        str(checkpoint_dir),
    ]
    if init_model_checkpoint is not None:
        cmd.extend(["--initialize_model_from_checkpoint_path", str(init_model_checkpoint)])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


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
) -> int:
    """Launch Levanter with 8.5h graceful timeout and background HF Hub checkpoint pushes."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    init_model_checkpoint: Path | None = None
    if not dry_run:
        preflight_check(config_path, hf_model_repo=hf_model_repo)
        if hf_model_repo:
            try:
                pull_latest_branch_from_hub(hf_model_repo, stage=stage, checkpoint_dir=checkpoint_dir)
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

    cmd = build_levanter_command(
        config_path=config_path,
        checkpoint_dir=checkpoint_dir,
        init_model_checkpoint=init_model_checkpoint,
        extra_args=extra_args,
    )
    if dry_run:
        print("DRY RUN:", " ".join(cmd))
        return 0

    print("[runner] Launching:", " ".join(cmd), flush=True)
    deadline = time.monotonic() + max_runtime_minutes * 60.0
    proc = subprocess.Popen(cmd)
    uploaded_steps: set[int] = set()
    in_flight: dict[Future[str], tuple[int, Path]] = {}
    graceful_sent = False

    def _handle_external_signal(signum: int, _frame: object) -> None:
        nonlocal graceful_sent
        if not graceful_sent and proc.poll() is None:
            print(f"[runner] Received signal {signum}; forwarding SIGTERM for graceful checkpoint & upload.")
            proc.send_signal(signal.SIGTERM)
            graceful_sent = True

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _handle_external_signal)

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            try:
                while True:
                    ret = proc.poll()
                    now = time.monotonic()

                    if now >= deadline and not graceful_sent and ret is None:
                        print(f"[runner] Reached {max_runtime_minutes:.0f}m budget; sending SIGTERM for graceful checkpoint & exit.")
                        proc.send_signal(signal.SIGTERM)
                        graceful_sent = True

                    # Harvest finished uploads
                    done_futures = [f for f in in_flight if f.done()]
                    for fut in done_futures:
                        step, _ = in_flight.pop(fut)
                        try:
                            branch = fut.result()
                            uploaded_steps.add(step)
                            print(f"[hub] Pushed checkpoint branch {branch}")
                        except Exception as exc:
                            print(f"[hub] Failed upload for step {step}: {exc}", file=sys.stderr)

                    # Enqueue any new completed checkpoints matching cadence (or final checkpoint on shutdown)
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
                print("[runner] Interrupted; sending SIGTERM to Levanter and waiting for checkpoint...", file=sys.stderr)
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
                            print(f"[hub] Emergency-pushed checkpoint branch {branch}")
                        except Exception as exc:
                            print(f"[hub] Emergency upload failed for step {last_step}: {exc}", file=sys.stderr)
                return 130
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)


def main() -> None:
    parser = argparse.ArgumentParser(description="8.5-hour auto-resume TPU runner for Unrealistic-Alpha.")
    parser.add_argument("--config", type=Path, required=True, help="Levanter YAML config path.")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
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
    )
    raise SystemExit(code)


if __name__ == "__main__":
    main()
