# How to run V3.9.5 (Qwen3-8B, Unsloth + TRL SFTTrainer and GRPOTrainer)

Everything runs on Kaggle with **GPU T4 x2** and **Internet on**. The only input you need to add yourself is the
public dataset **`nusratjmim/xslumdata`** (Bengali XL-Sum: `bengali_train/val/test.jsonl`).

Where the two trainers are:

* `v395/sft_train.py` — Unsloth `FastLanguageModel` (4-bit Qwen3-8B) + **TRL `SFTTrainer` / `SFTConfig`**, LoRA r=16,
  lr 1e-4, 2 epochs, both GPUs (DDP via `torchrun`).
* `v395/grpo_train.py` — Unsloth `FastLanguageModel` (Unsloth generation for the rollouts) + **TRL `GRPOTrainer` /
  `GRPOConfig`**, KL penalty beta = 0.04 to the SFT model, mDeBERTa NLI reward, both GPUs (DDP via `torchrun`).

## Option A — one notebook (easiest)

1. Kaggle → *New Notebook* → *File → Import Notebook* → upload `v3.9.5.ipynb`.
2. Right panel: *Accelerator* = **GPU T4 x2**, *Internet* = **On**, *Add Input* → `nusratjmim/xslumdata`.
3. Optional but recommended first: in the last cell set `PART = "smoke"` and *Run All* (allow 1–2 hours; tiny sizes,
   checks every step end to end).
4. **Part 1** — set `PART = "p1"`, then *Save Version* → *Save & Run All (Commit)*. About 4.5 hours.
   It prepares the data (1,200 train / 512 GRPO / 128 val / 256 test), runs zero-shot and the CAG/RAG ablation,
   trains SFT, evaluates the four SFT checkpoints with vLLM and picks one on validation.
5. **Part 2** (GRPO) — new copy of the notebook, *Add Input* → *Notebook Output* → your Part 1 notebook,
   `PART = "p2"`, commit. About 4.5–5.5 hours.
6. **Part 3** (CAG+RAG self-refinement + final tables) — new copy, add the Part 1 output (and the Part 2 output if
   it has finished), `PART = "p3b"`, commit. About 2 hours. (`p3` is the older variant where the SFT adapter also
   refines; it changed no summaries.)
   Parts 2 and 3 can run at the same time after Part 1 if your account allows two GPU sessions. With Part 2 attached, Part 3 uses GRPO if
   `reports/selection_p2.json` says `"final_model": "grpo"`; leave it out to refine the SFT model, as we did.
7. Optional *Part 4* — CPU only, attach the outputs of Parts 1–3, `PART = "report"`: final merged tables.

Use *Save & Run All (Commit)* rather than interactive cells for Parts 1–3: commits keep running when the browser
is closed and keep `/kaggle/working` as the notebook output that the next part attaches.

## Option B — Kaggle CLI

`kaggle_cli/` has the bootstrap script and kernel-metadata templates. Replace `YOUR_KAGGLE_USERNAME`, upload the
`v395/*.py` files plus `kaggle_cli/code_dataset/v395_code_dataset.txt` as a private dataset named
`bangla-v395-code`, then `kaggle kernels push -p kaggle_cli/p1_sft` (and later p2/p3/p4).

## What to send back

From each part's output: `v395/reports/` (all JSON/MD/CSV, small) and, for Part 1 and Part 2, `v395/runs/sft_selected/`
and `v395/runs/grpo_selected/` (LoRA adapters, ~175 MB each). The final tables are in
`v395/reports/results_table.md` (generated from the prediction files, not typed by hand).

## If a part stops early

* Look at `v395/reports/status_<part>.json` (which step failed) and `v395/logs/<step>.log`.
* A crashed Part 1 or Part 2 can be resumed: start the same part again and attach the crashed run's output; finished
  SFT or GRPO training and finished generations are reused instead of recomputed.

## Notes

* Do not change the seeds or sizes in `v395/config.py` if results must be comparable with ours: the first 64 test
  articles are exactly V3.9.4's locked test set.
* Package versions are pinned inside the code (vLLM 0.26.0, bitsandbytes 0.50.2, Unsloth 2026.12.3,
  unsloth-zoo 2026.12.2, TRL 1.13.0); torch stays at the Kaggle image's 2.11.0.
