"""Week 4 SFT + DPO post-training on Kaggle TPU v5e-8 using EasyDeL (JAX/Flax)."""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class EasyDeLPostTrainConfig:
    """Hyperparameters tuned for 450M parameter SFT -> DPO on TPU v5e-8 (dp=8)."""

    base_model_repo: str
    dataset_repo: str
    output_model_repo: str | None = None
    sft_file: str = "post_train/sft_train.jsonl"
    dpo_file: str = "post_train/dpo_train.jsonl"
    work_dir: str = "/kaggle/working/post_train"
    max_seq_len: int = 2048
    # Stage 3A: SFT (~140k rows, 2 epochs, global batch 256 -> ~1,100 steps)
    sft_epochs: int = 2
    sft_batch_size: int = 256
    sft_learning_rate: float = 2.0e-5
    sft_warmup_ratio: float = 0.05
    sft_weight_decay: float = 0.01
    # Stage 3B: DPO (~40k pairs, 1 epoch, global batch 128 -> ~310 steps)
    dpo_epochs: int = 1
    dpo_batch_size: int = 128
    dpo_learning_rate: float = 7.5e-7
    dpo_beta: float = 0.1
    dpo_warmup_ratio: float = 0.10


def run_easydel_post_train(cfg: EasyDeLPostTrainConfig, dry_run: bool = False) -> dict[str, object]:
    """Execute Stage 3A SFT followed by Stage 3B DPO via EasyDeL on TPU v5e-8."""
    summary = asdict(cfg)
    if dry_run:
        print("DRY RUN EasyDeL Post-Training Config:")
        for k, v in summary.items():
            print(f"  {k}: {v}")
        return summary

    import jax
    import jax.numpy as jnp
    from datasets import load_dataset
    from easydel import (
        AutoEasyDeLModelForCausalLM,
        DPOConfig,
        DPOTrainer,
        SFTConfig,
        SFTTrainer,
    )
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer

    assert len(jax.devices()) >= 1, "No JAX devices detected."
    work = Path(cfg.work_dir)
    sft_out = work / "sft_final"
    dpo_out = work / "dpo_final"
    sft_out.mkdir(parents=True, exist_ok=True)
    dpo_out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_repo, revision="base")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|pad|>"

    # 1. Load souped base model onto 8-way data-parallel mesh (bfloat16)
    model = AutoEasyDeLModelForCausalLM.from_pretrained(
        cfg.base_model_repo,
        revision="base",
        dtype=jnp.bfloat16,
        param_dtype=jnp.bfloat16,
        sharding_axis_dims=(1, 1, 1, -1, 1),  # dp=8 on TPU v5e-8
    )

    # 2. Stage 3A: Supervised Fine-Tuning (SFT)
    sft_ds = load_dataset(cfg.dataset_repo, data_files=cfg.sft_file, split="train")
    sft_args = SFTConfig(
        save_directory=str(sft_out),
        model_name="unrealistic-alpha-450m-sft",
        num_train_epochs=cfg.sft_epochs,
        total_batch_size=cfg.sft_batch_size,
        learning_rate=cfg.sft_learning_rate,
        warmup_steps=max(10, int(0.05 * (len(sft_ds) * cfg.sft_epochs // cfg.sft_batch_size))),
        weight_decay=cfg.sft_weight_decay,
        max_sequence_length=cfg.max_seq_len,
        optimizer="adamw",
        scheduler="cosine",
        do_last_save=True,
        packing=True,
        dataset_text_field="text",
    )
    sft_trainer = SFTTrainer(
        arguments=sft_args,
        model=model,
        processing_class=tokenizer,
        train_dataset=sft_ds,
    )
    sft_state = sft_trainer.train()
    sft_state.model.save_pretrained(str(sft_out))
    tokenizer.save_pretrained(str(sft_out))

    api = HfApi(token=os.environ.get("HF_TOKEN")) if cfg.output_model_repo else None
    if api and cfg.output_model_repo:
        api.create_branch(repo_id=cfg.output_model_repo, branch="sft-final", repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(sft_out),
            repo_id=cfg.output_model_repo,
            repo_type="model",
            revision="sft-final",
            commit_message="Upload Stage 3A SFT checkpoint (sft-final)",
        )

    # 3. Stage 3B: Direct Preference Optimization (DPO)
    dpo_ds = load_dataset(cfg.dataset_repo, data_files=cfg.dpo_file, split="train")
    ref_model = AutoEasyDeLModelForCausalLM.from_pretrained(
        str(sft_out),
        dtype=jnp.bfloat16,
        param_dtype=jnp.bfloat16,
        sharding_axis_dims=(1, 1, 1, -1, 1),
    )
    dpo_args = DPOConfig(
        save_directory=str(dpo_out),
        model_name="unrealistic-alpha-450m-dpo",
        num_train_epochs=cfg.dpo_epochs,
        total_batch_size=cfg.dpo_batch_size,
        learning_rate=cfg.dpo_learning_rate,
        beta=cfg.dpo_beta,
        max_length=cfg.max_seq_len,
        max_prompt_length=1024,
        optimizer="adamw",
        scheduler="cosine",
        do_last_save=True,
    )
    dpo_trainer = DPOTrainer(
        arguments=dpo_args,
        model=sft_state.model,
        reference_model=ref_model,
        processing_class=tokenizer,
        train_dataset=dpo_ds,
    )
    dpo_state = dpo_trainer.train()
    dpo_state.model.save_pretrained(str(dpo_out))
    tokenizer.save_pretrained(str(dpo_out))

    if api and cfg.output_model_repo:
        api.upload_folder(
            folder_path=str(dpo_out),
            repo_id=cfg.output_model_repo,
            repo_type="model",
            revision="main",
            commit_message="Promote Stage 3B DPO aligned Unrealistic-Alpha 450M to main",
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="EasyDeL TPU v5e-8 Stage 3 SFT + DPO trainer.")
    parser.add_argument("--base-model-repo", type=str, required=True)
    parser.add_argument("--dataset-repo", type=str, required=True)
    parser.add_argument("--output-model-repo", type=str, default=None)
    parser.add_argument("--work-dir", type=str, default="/kaggle/working/post_train")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = EasyDeLPostTrainConfig(
        base_model_repo=args.base_model_repo,
        dataset_repo=args.dataset_repo,
        output_model_repo=args.output_model_repo,
        work_dir=args.work_dir,
    )
    run_easydel_post_train(cfg, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
