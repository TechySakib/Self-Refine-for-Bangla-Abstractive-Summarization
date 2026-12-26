"""Supervised fine-tuning, the main V3.9.5 training stage (change 2), with Unsloth + TRL SFTTrainer.

Launch: torchrun --standalone --nproc_per_node 2 -m v395.sft_train --out <dir>

* Unsloth FastLanguageModel (4-bit Qwen3-8B) + TRL SFTTrainer / SFTConfig, as the supervisor asked.
  The dataset is pre-tokenized with an explicit `labels` column (prompt tokens = -100), which both TRL
  and Unsloth's patched SFTTrainer use as-is: the loss covers only the assistant JSON summary.

* Same 4-bit Qwen3-8B NF4 base as V3.9.4, LoRA r=16 / alpha=32 on all attention and MLP projections.
* Learning rate 1e-4 with cosine decay (V3.9.4: 2e-6, which barely moved a LoRA adapter),
  two epochs over >= 1,000 articles, global batch 16 (1 x 8 accumulation x 2 GPUs, DDP).
* Loss only on the assistant JSON summary; the CAG+RAG prompt tokens are masked.
* Four candidate adapters are saved at 25/50/75/100 % of the steps; validation loss is computed
  at each of them. The adapter used later is chosen from these on validation generations only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from . import config as C
from .data import read_jsonl


def env_info():
    import importlib.metadata as md
    info = {}
    for pkg in ("torch", "transformers", "unsloth", "unsloth-zoo", "trl", "peft", "bitsandbytes", "vllm", "accelerate"):
        try:
            info[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            info[pkg] = None
    info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=C.SFT_LR)
    ap.add_argument("--epochs", type=float, default=C.SFT_EPOCHS)
    ap.add_argument("--grad_accum", type=int, default=C.SFT_GRAD_ACCUM)
    ap.add_argument("--max_hours", type=float, default=6.0)
    ap.add_argument("--limit", type=int, default=None, help="smoke runs only")
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    from unsloth import FastLanguageModel  # must be imported before TRL so Unsloth can patch SFTTrainer
    import inspect
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    model, tok = FastLanguageModel.from_pretrained(model_name=C.BASE_MODEL_BNB, max_seq_length=C.MAX_SEQ_LENGTH,
                                                   dtype=None, load_in_4bit=True, device_map={"": local_rank})
    model = FastLanguageModel.get_peft_model(model, r=C.LORA_R, lora_alpha=C.LORA_ALPHA, lora_dropout=0,
                                             bias="none", target_modules=C.LORA_TARGETS,
                                             use_gradient_checkpointing="unsloth", random_state=C.SEED)
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    if end_id is None or end_id == tok.unk_token_id:
        end_id = tok.eos_token_id
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    def encode(rows):
        items, skipped = [], []
        for r in rows:
            if not r.get("sft_target"):
                skipped.append((r["id"], "no_target")); continue
            p = tok(r["prompt"], add_special_tokens=False)["input_ids"]
            t = tok(r["sft_target"], add_special_tokens=False)["input_ids"] + [end_id]
            if len(p) + len(t) > C.MAX_SEQ_LENGTH:
                skipped.append((r["id"], f"too_long_{len(p) + len(t)}")); continue
            items.append({"input_ids": p + t, "labels": [-100] * len(p) + t})
        return items, skipped

    train_rows = read_jsonl(C.DATA_DIR / "train.jsonl")
    val_rows = read_jsonl(C.DATA_DIR / "validation.jsonl")
    if args.limit:
        train_rows, val_rows = train_rows[:args.limit], val_rows[:max(4, args.limit // 4)]
    train_items, train_skipped = encode(train_rows)
    val_items, _ = encode(val_rows)
    if len(train_items) != len(train_rows):
        raise RuntimeError(f"SFT would drop rows: {train_skipped[:10]}")

    train_ds = Dataset.from_list(train_items)
    val_ds = Dataset.from_list(val_items)

    steps_per_epoch = math.ceil(len(train_items) / (C.SFT_PER_DEVICE_BATCH * args.grad_accum * world))
    total_steps = max(1, math.ceil(steps_per_epoch * args.epochs))
    ckpt_steps = sorted({max(1, int(round(total_steps * f))) for f in C.SFT_CHECKPOINT_FRACTIONS})

    class Checkpointer(TrainerCallback):
        def __init__(self):
            self.saved = []

        def _save(self, state, model, tag):
            if state.is_world_process_zero:
                d = out / f"ckpt_step{state.global_step:04d}"
                model.save_pretrained(str(d))
                tok.save_pretrained(str(d))
                self.saved.append({"step": state.global_step, "epoch": state.epoch, "dir": str(d), "tag": tag,
                                   "elapsed_min": round((time.time() - t_start) / 60, 1)})
                (out / "checkpoints.json").write_text(json.dumps(self.saved, indent=2))

        def on_step_end(self, args_, state, control, model=None, **kw):
            over = (time.time() - t_start) / 3600 > args.max_hours
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                flag = torch.tensor([1 if over else 0], device=f"cuda:{local_rank}")
                torch.distributed.broadcast(flag, src=0)  # all ranks follow rank 0's decision
                over = bool(flag.item())
            if state.global_step in ckpt_steps:
                self._save(state, model, "planned")
                control.should_evaluate = True
                if over:
                    control.should_training_stop = True
            elif over:
                self._save(state, model, "time_guard")
                control.should_evaluate = True
                control.should_training_stop = True
            return control

    kw = dict(
        output_dir=str(out / "trainer_tmp"), per_device_train_batch_size=C.SFT_PER_DEVICE_BATCH,
        per_device_eval_batch_size=1, gradient_accumulation_steps=args.grad_accum, num_train_epochs=args.epochs,
        learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_steps=C.SFT_WARMUP_RATIO,  # transformers 5: a float < 1 is a fraction of total steps (warmup_ratio was removed)
        weight_decay=C.SFT_WEIGHT_DECAY, max_grad_norm=1.0, fp16=True, bf16=False, optim="adamw_8bit",
        logging_steps=5, eval_strategy="no", save_strategy="no", report_to="none", seed=C.SEED,
        data_seed=C.SEED, ddp_find_unused_parameters=False, dataloader_pin_memory=False, dataloader_num_workers=0,
        max_length=C.MAX_SEQ_LENGTH, packing=False, dataset_num_proc=1, completion_only_loss=None)
    supported = set(inspect.signature(SFTConfig.__init__).parameters)
    dropped = sorted(k for k in kw if k not in supported)
    if any(k in dropped for k in ("warmup_steps", "learning_rate", "num_train_epochs", "max_length",
                                  "gradient_accumulation_steps", "lr_scheduler_type")):
        raise RuntimeError(f"essential SFTConfig keys not supported by this TRL: {dropped}")
    sft_args = SFTConfig(**{k: v for k, v in kw.items() if k in supported})
    cb = Checkpointer()
    trainer = SFTTrainer(model=model, processing_class=tok, args=sft_args, train_dataset=train_ds,
                         eval_dataset=val_ds, callbacks=[cb])
    if local_rank == 0:
        print("SFTTrainer:", type(trainer).__name__, "| collator:", type(trainer.data_collator).__name__,
              "| dropped config keys:", dropped, flush=True)
    # Prove that the prompt stays masked after collation (transformers' collator of the same name would not).
    probe = trainer.data_collator([{k: train_items[0][k] for k in ("input_ids", "labels")}])
    n_sup, n_exp = int((probe["labels"] != -100).sum()), sum(x != -100 for x in train_items[0]["labels"])
    if n_sup != n_exp:
        raise RuntimeError(f"prompt masking lost in {type(trainer.data_collator)}: {n_sup} supervised tokens, expected {n_exp}")
    train_out = trainer.train()
    if local_rank == 0:
        meta = {
            "version": C.VERSION, "stage": "sft", "trainer": f"trl.SFTTrainer ({type(trainer).__name__})",
            "data_collator": type(trainer.data_collator).__name__, "dropped_config_keys": dropped,
            "world_size": world, "lr": args.lr, "epochs": args.epochs,
            "grad_accum": args.grad_accum, "global_batch": C.SFT_PER_DEVICE_BATCH * args.grad_accum * world,
            "train_examples": len(train_items), "val_examples": len(val_items), "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps, "checkpoint_steps": ckpt_steps, "checkpoints": cb.saved,
            "train_runtime_sec": round(time.time() - t_start, 1), "train_metrics": train_out.metrics,
            "log_history": trainer.state.log_history, "lora": {"r": C.LORA_R, "alpha": C.LORA_ALPHA},
            "max_seq_length": C.MAX_SEQ_LENGTH, "base_model": C.BASE_MODEL_BNB, "env": env_info(),
            "config": C.as_dict(),
        }
        (out / "sft_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        print(json.dumps({k: meta[k] for k in ("train_runtime_sec", "checkpoint_steps", "total_steps")}), flush=True)


if __name__ == "__main__":
    main()
