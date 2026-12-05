"""Model souping utility for averaging final Stage-2 .npz and HF safetensors checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np


def soup_numpy_checkpoints(state_dicts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Uniformly average matching parameter arrays in float32 for numerical stability."""
    if not state_dicts:
        raise ValueError("Need at least one checkpoint to soup.")

    ref_keys = set(state_dicts[0].keys())
    for idx, sd in enumerate(state_dicts[1:], start=1):
        if set(sd.keys()) != ref_keys:
            raise ValueError(f"Checkpoint {idx} keys do not match checkpoint 0.")

    averaged: dict[str, np.ndarray] = {}
    n = float(len(state_dicts))
    for key in sorted(ref_keys):
        acc = np.zeros_like(state_dicts[0][key], dtype=np.float32)
        for sd in state_dicts:
            arr = sd[key].astype(np.float32)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite values detected in tensor '{key}'.")
            acc += arr
        averaged[key] = acc / n
    return averaged


def soup_npz_files(checkpoint_paths: list[Path], output_path: Path) -> Path:
    """Load multiple .npz weight files, average in float32, and save souped weights + metadata."""
    loaded = [dict(np.load(p)) for p in checkpoint_paths]
    souped = soup_numpy_checkpoints(loaded)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **souped)

    meta_path = output_path.with_suffix(".soup_meta.json")
    meta_path.write_text(
        json.dumps({"inputs": [str(p) for p in checkpoint_paths], "num_tensors": len(souped)}, indent=2),
        encoding="utf-8",
    )
    return output_path


def _load_safetensors_dir(ckpt_dir: Path) -> dict[str, Any]:
    """Load single or sharded .safetensors files from an HF checkpoint directory into PyTorch float32 tensors."""
    import torch
    from safetensors.torch import load_file

    st_files = sorted(ckpt_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {ckpt_dir}")
    merged: dict[str, torch.Tensor] = {}
    for st_file in st_files:
        part = load_file(str(st_file), device="cpu")
        merged.update({k: v.to(torch.float32) for k, v in part.items()})
    return merged


def soup_hf_safetensors(
    checkpoint_dirs: list[Path],
    output_dir: Path,
    dtype: str = "bfloat16",
    push_to_hub: str | None = None,
    revision: str = "base",
) -> Path:
    """Average multiple HuggingFace safetensors checkpoints in float32, save in target dtype, and optionally push."""
    if not checkpoint_dirs:
        raise ValueError("Need at least one HF checkpoint directory to soup.")

    import torch
    from safetensors.torch import save_file

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if dtype not in dtype_map:
        raise ValueError(f"Unsupported dtype '{dtype}'; choose from {sorted(dtype_map)}")
    target_dtype = dtype_map[dtype]

    acc: dict[str, torch.Tensor] = {}
    ref_keys: set[str] | None = None
    for idx, ckpt_dir in enumerate(checkpoint_dirs):
        sd = _load_safetensors_dir(ckpt_dir)
        if ref_keys is None:
            ref_keys = set(sd.keys())
            acc = sd
        else:
            if set(sd.keys()) != ref_keys:
                raise ValueError(f"HF checkpoint {idx} ({ckpt_dir}) tensor keys do not match checkpoint 0.")
            for k in ref_keys:
                if not torch.isfinite(sd[k]).all():
                    raise ValueError(f"Non-finite values in tensor '{k}' of {ckpt_dir}")
                acc[k] = acc[k] + sd[k]

    n = float(len(checkpoint_dirs))
    averaged = {k: (acc[k] / n).to(target_dtype).contiguous() for k in sorted(ref_keys or ())}

    output_dir.mkdir(parents=True, exist_ok=True)
    for meta_file in checkpoint_dirs[-1].iterdir():
        if meta_file.is_file() and not meta_file.name.endswith(".safetensors") and meta_file.name != "model.safetensors.index.json":
            shutil.copy2(meta_file, output_dir / meta_file.name)

    cfg_path = output_dir / "config.json"
    if cfg_path.exists():
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg_data["torch_dtype"] = dtype
        cfg_path.write_text(json.dumps(cfg_data, indent=2) + "\n", encoding="utf-8")

    save_file(averaged, str(output_dir / "model.safetensors"), metadata={"format": "pt"})
    (output_dir / "soup_meta.json").write_text(
        json.dumps(
            {
                "inputs": [str(p) for p in checkpoint_dirs],
                "num_tensors": len(averaged),
                "dtype": dtype,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.create_repo(repo_id=push_to_hub, repo_type="model", exist_ok=True)
        api.create_branch(repo_id=push_to_hub, branch=revision, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(output_dir),
            repo_id=push_to_hub,
            repo_type="model",
            revision=revision,
            commit_message=f"Upload souped Stage-2 checkpoint ({len(checkpoint_dirs)} checkpoints, {dtype})",
        )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Average final Stage-2 checkpoints (.npz or HF safetensors dirs).")
    parser.add_argument("checkpoints", nargs="+", type=Path, help="Input .npz files or HF checkpoint directories.")
    parser.add_argument("--output", type=Path, required=True, help="Output .npz path or HF directory.")
    parser.add_argument("--format", dest="ckpt_format", choices=["auto", "npz", "hf"], default="auto")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--push-to-hub", type=str, default=None, help="Optional HF model repo ID for HF souped output.")
    parser.add_argument("--revision", type=str, default="base", help="Target HF branch when pushing HF souped weights.")
    args = parser.parse_args()

    fmt = args.ckpt_format
    if fmt == "auto":
        fmt = "hf" if all(p.is_dir() for p in args.checkpoints) else "npz"

    if fmt == "hf":
        out = soup_hf_safetensors(
            args.checkpoints,
            args.output,
            dtype=args.dtype,
            push_to_hub=args.push_to_hub,
            revision=args.revision,
        )
        print(f"Saved souped HF safetensors ({args.dtype}) from {len(args.checkpoints)} checkpoints -> {out}")
    else:
        out = soup_npz_files(args.checkpoints, args.output)
        print(f"Saved souped base weights from {len(args.checkpoints)} checkpoints -> {out}")


if __name__ == "__main__":
    main()
