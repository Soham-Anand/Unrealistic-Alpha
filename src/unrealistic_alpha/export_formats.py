"""Multi-format release exporter: HF safetensors (bf16/fp16), GGUF (F16/Q8_0/Q4_K_M), Ollama Modelfile, and optional MLX."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from unrealistic_alpha.post_train_prep import DEFAULT_SYSTEM_PROMPT


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_ollama_modelfile(gguf_filename: str, output_dir: Path, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> Path:
    """Write a ChatML + <think>/<tool_call>-compatible Ollama Modelfile next to exported GGUF weights."""
    output_dir.mkdir(parents=True, exist_ok=True)
    modelfile_path = output_dir / "Modelfile"
    content = f"""FROM ./{gguf_filename}

TEMPLATE \"\"\"{{{{- if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{- end }}}}
{{{{- range .Messages }}}}
<|im_start|>{{{{ .Role }}}}
{{{{ .Content }}}}<|im_end|>
{{{{- end }}}}
<|im_start|>assistant
\"\"\"

SYSTEM \"\"\"{system_prompt}\"\"\"

PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
PARAMETER temperature 0.6
PARAMETER top_p 0.9
PARAMETER num_ctx 2048
"""
    modelfile_path.write_text(content, encoding="utf-8")
    return modelfile_path


def cast_hf_safetensors(hf_dir: Path, output_dir: Path, dtype: str = "bfloat16") -> Path:
    """Convert an exported HF model directory to clean single-file safetensors in bfloat16/float16/float32."""
    import torch
    from safetensors.torch import load_file, save_file

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if dtype not in dtype_map:
        raise ValueError(f"Unsupported dtype '{dtype}'")
    target = dtype_map[dtype]

    st_files = sorted(hf_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {hf_dir}")

    merged: dict[str, torch.Tensor] = {}
    for st_file in st_files:
        for k, v in load_file(str(st_file), device="cpu").items():
            merged[k] = v.to(target).contiguous()

    output_dir.mkdir(parents=True, exist_ok=True)
    for item in hf_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and item.name != "model.safetensors.index.json":
            shutil.copy2(item, output_dir / item.name)

    cfg_path = output_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["torch_dtype"] = dtype
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    save_file(merged, str(output_dir / "model.safetensors"), metadata={"format": "pt"})
    return output_dir


def export_gguf_suite(
    hf_dir: Path,
    gguf_dir: Path,
    llama_cpp_dir: Path,
    quants: tuple[str, ...] = ("F16", "Q8_0", "Q4_K_M"),
) -> dict[str, Path]:
    """Convert an HF Llama directory to GGUF F16 and quantized GGUF variants using llama.cpp."""
    conv_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not conv_script.exists():
        raise FileNotFoundError(f"llama.cpp converter not found at {conv_script}")

    gguf_dir.mkdir(parents=True, exist_ok=True)
    f16_path = gguf_dir / "unrealistic-alpha-450m-F16.gguf"
    subprocess.run(
        [sys.executable, str(conv_script), str(hf_dir), "--outfile", str(f16_path), "--outtype", "f16"],
        check=True,
    )

    outputs: dict[str, Path] = {}
    if "F16" in quants:
        outputs["F16"] = f16_path

    quant_bin = shutil.which("llama-quantize") or str(llama_cpp_dir / "build" / "bin" / "llama-quantize")
    for q in quants:
        if q == "F16":
            continue
        if not Path(quant_bin).exists() and shutil.which(str(quant_bin)) is None:
            raise FileNotFoundError(
                f"llama-quantize binary not found ({quant_bin}); build llama.cpp or omit '{q}'."
            )
        q_path = gguf_dir / f"unrealistic-alpha-450m-{q}.gguf"
        subprocess.run([str(quant_bin), str(f16_path), str(q_path), q], check=True)
        outputs[q] = q_path

    default_gguf = outputs.get("Q8_0") or outputs.get("Q4_K_M") or f16_path
    write_ollama_modelfile(default_gguf.name, gguf_dir)
    if "F16" not in quants and f16_path.exists():
        f16_path.unlink()
    return outputs


def export_all_formats(
    hf_dir: Path,
    output_root: Path,
    llama_cpp_dir: Path | None = None,
    quants: tuple[str, ...] = ("F16", "Q8_0", "Q4_K_M"),
    export_mlx: bool = False,
    push_to_hub: str | None = None,
    revision: str = "main",
) -> dict[str, Any]:
    """Export HF safetensors (bf16), GGUF variants, Ollama Modelfile, optional MLX, and checksum manifest."""
    output_root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"source_hf_dir": str(hf_dir), "artifacts": []}

    bf16_dir = output_root / "hf_bf16"
    cast_hf_safetensors(hf_dir, bf16_dir, dtype="bfloat16")
    for f in sorted(bf16_dir.iterdir()):
        if f.is_file():
            manifest["artifacts"].append({"format": "hf_bf16", "file": f.name, "bytes": f.stat().st_size, "sha256": _sha256_file(f)})

    gguf_dir = output_root / "gguf"
    if llama_cpp_dir is not None and llama_cpp_dir.exists():
        gguf_outputs = export_gguf_suite(bf16_dir, gguf_dir, llama_cpp_dir=llama_cpp_dir, quants=quants)
        for q_name, q_path in gguf_outputs.items():
            manifest["artifacts"].append({"format": f"gguf_{q_name}", "file": q_path.name, "bytes": q_path.stat().st_size, "sha256": _sha256_file(q_path)})
        modelfile = gguf_dir / "Modelfile"
        if modelfile.exists():
            manifest["artifacts"].append({"format": "ollama_modelfile", "file": "Modelfile", "bytes": modelfile.stat().st_size, "sha256": _sha256_file(modelfile)})
    else:
        write_ollama_modelfile("unrealistic-alpha-450m-Q8_0.gguf", gguf_dir)

    if export_mlx:
        import importlib.util

        if importlib.util.find_spec("mlx_lm") is None:
            raise RuntimeError("mlx_lm not installed; install mlx-lm on Apple Silicon before using --export-mlx")
        mlx_dir = output_root / "mlx_4bit"
        subprocess.run([sys.executable, "-m", "mlx_lm.convert", "--hf-path", str(bf16_dir), "--mlx-path", str(mlx_dir), "-q"], check=True)
        for f in sorted(mlx_dir.iterdir()):
            if f.is_file():
                manifest["artifacts"].append({"format": "mlx_4bit", "file": f.name, "bytes": f.stat().st_size, "sha256": _sha256_file(f)})

    manifest_path = output_root / "export_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.create_repo(repo_id=push_to_hub, repo_type="model", exist_ok=True)
        api.create_branch(repo_id=push_to_hub, branch=revision, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(bf16_dir), repo_id=push_to_hub, repo_type="model", revision=revision, commit_message=f"Upload bf16 HF weights to {revision}")
        if gguf_dir.exists() and any(gguf_dir.glob("*.gguf")):
            api.upload_folder(folder_path=str(gguf_dir), repo_id=push_to_hub, path_in_repo="gguf", repo_type="model", revision=revision, commit_message="Upload GGUF + Ollama Modelfile")

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export HF Llama model into bfloat16 safetensors, GGUF, Ollama Modelfile, and optional MLX.")
    parser.add_argument("--hf-dir", type=Path, required=True, help="Input HF model directory.")
    parser.add_argument("--output-root", type=Path, required=True, help="Output release bundle directory.")
    parser.add_argument("--llama-cpp-dir", type=Path, default=None, help="Path to cloned llama.cpp repo for GGUF conversion.")
    parser.add_argument("--quants", nargs="+", default=["F16", "Q8_0", "Q4_K_M"])
    parser.add_argument("--export-mlx", action="store_true")
    parser.add_argument("--push-to-hub", type=str, default=None)
    parser.add_argument("--revision", type=str, default="main")
    args = parser.parse_args()

    manifest = export_all_formats(
        hf_dir=args.hf_dir,
        output_root=args.output_root,
        llama_cpp_dir=args.llama_cpp_dir,
        quants=tuple(args.quants),
        export_mlx=args.export_mlx,
        push_to_hub=args.push_to_hub,
        revision=args.revision,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
