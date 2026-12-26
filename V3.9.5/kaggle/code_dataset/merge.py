"""Merge the selected SFT LoRA adapter into the 16-bit (bf16) Qwen3-8B weights (CPU).

Why: TRL/Unsloth compute the GRPO KL reference by disabling the LoRA adapter. If GRPO simply kept
training the SFT adapter, the reference would be the zero-shot base model and the KL term would pull
the policy back towards zero-shot behaviour. Merging SFT into the base first, then training a fresh
GRPO adapter on top, makes the KL reference exactly the SFT policy (change 5).

CLI: python -m v395.merge --adapter <dir> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from . import config as C


def fp16_base_dir():
    from huggingface_hub import snapshot_download
    # Same HF cache snapshot that vLLM serves, so the 16 GB checkpoint is downloaded only once.
    return Path(snapshot_download(C.BASE_MODEL_FP16,
                                  allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "merges.txt",
                                                  "vocab.json"]))


def merge(adapter, out):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # The Kaggle image ships torchao 0.10; PEFT raises on any torchao < 0.16 while choosing a LoRA layer
    # class. No torchao weights are used here, so report it as unavailable to PEFT's dispatcher.
    import peft.tuners.lora.torchao as _peft_torchao
    _peft_torchao.is_torchao_available = lambda: False

    out = Path(out)
    if (out / "merge_meta.json").exists():
        print("merged model already present:", out)
        return out
    t0 = time.time()
    base = fp16_base_dir()
    # Qwen3-8B is stored in bfloat16; merging in bf16 on CPU avoids fp16 CPU kernels and a lossy cast.
    try:  # transformers 5 renamed torch_dtype -> dtype
        model = AutoModelForCausalLM.from_pretrained(str(base), dtype=torch.bfloat16, device_map="cpu",
                                                     low_cpu_mem_usage=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(str(base), torch_dtype=torch.bfloat16, device_map="cpu",
                                                     low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, str(adapter))
    model = model.merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True, max_shard_size="2GB")
    AutoTokenizer.from_pretrained(str(base)).save_pretrained(str(out))
    for extra in ("generation_config.json",):
        if (base / extra).exists() and not (out / extra).exists():
            shutil.copy2(base / extra, out / extra)
    meta = {"adapter": str(adapter), "base": C.BASE_MODEL_FP16, "seconds": round(time.time() - t0, 1)}
    (out / "merge_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    merge(args.adapter, args.out)


if __name__ == "__main__":
    main()
