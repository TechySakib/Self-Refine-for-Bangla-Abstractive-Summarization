# V3.9.5 — CAG+RAG, SFT-main, vLLM, KL-GRPO, mDeBERTa NLI

Upgrade of the team's V3.9.4 pipeline (`../v3.9.4.ipynb`, `../v3.9.4B7`) for Bangla XL-Sum summarization with
Qwen3-8B. All code is in `v395/`; Kaggle kernels are in `kaggle/`.

## The six requested changes and where they are

| # | Request | Implementation | File |
|---|---|---|---|
| 1 | CAG + RAG | Every prompt = shared system prompt + **preloaded article block (CAG)** + **retrieved sentences (RAG)** + task. The article prefix is identical for drafting, critique and every refinement round, so vLLM's automatic prefix cache reuses the article's KV cache (hit rate is logged). RAG brings salient sentences beyond the CAG budget (drafting) or claim-specific evidence from the V3.9.4 hybrid BM25 retriever (refinement). Context ablation on validation: RAG-only (V3.9.4-style) vs CAG-only vs CAG+RAG at equal token budget. | `prompts.py`, `refine.py` |
| 2 | SFT as the main model, better training rate | **Unsloth + TRL `SFTTrainer`**: LoRA r=16, lr **1e-4** (V3.9.4: 2e-6), cosine, 2 epochs, global batch 16 on 2×T4 DDP, loss on the summary only, 4 candidate checkpoints chosen on validation only. | `sft_train.py` |
| 3 | ≥ 1,000 articles | 1,200 SFT train + 512 GRPO-pool (disjoint) + 128 val + 256 test. The first 224/64/64 rows are exactly V3.9.4's subsets (same seeds 42/43/44), so the 64 V3.9.4 locked-test articles are reported separately for a direct comparison. | `data.py` |
| 4 | vLLM | vLLM 0.26.0 for all evaluation and refinement: 16-bit `Qwen/Qwen3-8B` split over both T4s (tensor parallel 2) + LoRA adapters, prefix caching. 4-bit vLLM was measured first and was far slower on T4 (about 25 vs 65-100 generated tokens/s). GRPO rollouts use Unsloth's own generation, not vLLM. | `gen.py` |
| 5 | KL divergence against RL drift | **Unsloth + TRL `GRPOTrainer`** with β = 0.04 (V3.9.4: β = 0). The selected SFT adapter is merged into Qwen3-8B first and GRPO trains a fresh adapter, so the KL reference *is* the SFT policy (otherwise TRL would use the zero-shot base). Two-GPU DDP, 4 generations, 256 prompts (64 steps) from training articles not used in SFT. | `merge.py`, `grpo_train.py` |
| 6 | DeBERTa NLI instead of Qwen3 as validation step | Claim-level NLI with **mDeBERTa-v3-base-xnli-multilingual-nli-2mil7** over the RAG-retrieved evidence and SummaC-style windows of the whole article; used in the refinement gate, the checkpoint-selection score, the GRPO reward and as a reported metric. | `nli.py` |

**Why not `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`:** it is English-only. On a Kaggle T4 test (P0) it
classified only 3/7 hand-made Bangla NLI pairs correctly (it called "no one was killed" an entailment of
"five were killed"), and its tokenizer splits Bangla into single characters and `[UNK]`. The multilingual
sibling from the same author got 7/7. The English model remains selectable with `NLI_MODEL=...`.

## Other corrections relative to V3.9.4

* Instructions are written in compact English (the article, evidence and summaries stay Bangla). The
  Bangla instruction block cost ~830 Qwen3 tokens per prompt; Bangla text costs ~7 Qwen3 tokens per word.
  V3.9.4's 640-token input therefore showed the model only ~90 words of each article; V3.9.5 shows ~300.
* BERTScore: V3.9.4 used layer 24 of xlm-roberta-large, where every stage scored ≈ 0.987. V3.9.5 reports
  bert_score's default layer 17 as the main number and layer 24 for continuity.
* bitsandbytes is not preinstalled on the Kaggle image; 4-bit training needs it (pinned 0.50.2).

## Results (one training seed; full tables in `results/results_table.md`)

| Test, n=256 | R-1 | R-2 | R-L | chrF | BERTScore L17 | NLI support | NLI faith. | valid | words |
|---|---|---|---|---|---|---|---|---|---|
| Zero-shot | 0.1916 | 0.0629 | 0.1574 | 33.92 | 0.8815 | 0.906 | 0.875 | 0.996 | 27.2 |
| **SFT (main model)** | 0.2419 | 0.0978 | 0.2071 | 33.77 | 0.8931 | 0.910 | 0.852 | 0.973 | 17.3 |
| SFT merged (GRPO start) | 0.2374 | 0.0934 | 0.2018 | 33.80 | 0.8926 | 0.911 | 0.848 | 0.961 | 18.1 |
| GRPO + KL | 0.2382 | 0.0937 | 0.2030 | 33.89 | 0.8925 | 0.911 | 0.848 | 0.961 | 18.2 |
| SFT draft in P3b | 0.2414 | 0.0977 | 0.2073 | 33.72 | 0.8930 | 0.910 | 0.853 | 0.969 | 17.4 |
| + SR0, base model refines | 0.2413 | 0.0977 | 0.2074 | 33.71 | 0.8929 | 0.910 | 0.853 | 0.973 | 17.3 |
| + SR1, base model refines | 0.2397 | 0.0964 | 0.2051 | 33.60 | 0.8924 | 0.946 | 0.879 | 0.977 | 17.4 |

* **SFT is the gain.** Against zero-shot: R-1 +0.050, R-2 +0.035, R-L +0.050, BERTScore +0.012 (all p = 0.0002).
  chrF and NLI support do not change significantly. NLI faithfulness is lower (-0.023, p = 0.10) and slightly fewer
  summaries are valid (0.973 vs 0.996, p = 0.07).
* **GRPO + KL made no measurable difference** to its starting point (all p >= 0.24). KL stayed near 1e-5 over 64 steps,
  so the policy barely moved. There was no beta = 0 run, so this does not show that the KL term prevented drift.
  `selection_p2.json` says `grpo` because it compares GRPO only with the *merged* SFT model. The unmerged SFT adapter
  scored higher on validation (0.5908 vs 0.5895), so it is the final model.
* **Refinement by the SFT adapter (P3) changed 0 of 256 summaries.**
* **Refinement by the original Qwen3-8B (P3b):** SR1 changed 15 of 256. NLI support rose 0.910 -> 0.946 and NLI
  faithfulness 0.853 -> 0.879 (both p = 0.0002); ROUGE did not improve (R-L -0.002, p = 0.07) and BERTScore fell
  slightly (-0.0006, p = 0.026, q = 0.069). The acceptance gate uses the same NLI model as these two metrics, so part
  of that rise is built in. `results/sr1_changed_test_summaries.txt` lists all 15; some accepted revisions drop or
  reverse the main point. Needs human evaluation before any factuality claim.
* **SR0 vs SR1 is not a fair comparison.** 75 SR0 critiques on test (48 on validation) were malformed or cut off at
  448 tokens and could not be parsed.
* **CAG + RAG vs CAG only vs RAG only** (zero-shot, validation): no significant difference.
* P3b was added after P3's validation result; that decision and the choice of SR1 used validation only.

## Kaggle sessions (account `saminaislammim`)

| Session | Kernel | Attaches | Does | Expected time |
|---|---|---|---|---|
| P0 | `bangla-v395-p0-smoke` | data | environment checks | done (20 min) |
| P0b | `bangla-v395-p0b-smoke` | data, code | whole pipeline with tiny sizes | stopped at the merge step (PEFT/torchao version clash, since fixed); GRPO and refinement were not smoke-tested |
| P1 | `bangla-v395-p1-sft` | data, code | data prep → zero-shot + context ablation → SFT (2-GPU DDP) → evaluate 4 checkpoints → select on val → test | done (4.3 h) |
| P2 | `bangla-v395-p2-grpo` | + P1 | merge SFT → KL-GRPO (2-GPU DDP, Unsloth rollouts, NLI reward) → evaluate vs merged SFT → select on val → test | done (4.5 h) |
| P3 | `bangla-v395-p3-refine` | + P1 (+ P2) | refinement with the SFT adapter doing all steps (changed nothing) | done (1.7 h) |
| P3b | `bangla-v395-p3b-refine` | + P1 (+ P2) | SFT adapter drafts, original Qwen3-8B critiques and revises; SR0 vs SR1 with NLI gate on val → method frozen → test | done (1.6 h) |
| P4 | `bangla-v395-p4-report` | P1, P2, P3, P3b | CPU only: final tables, paired tests | minutes |

P2 and P3/P3b can run at the same time after P1. Refinement is checkpointed after every batch, and a watchdog restarts
it after 10 minutes without progress (one P3 run hung inside vLLM; cause not proven, asynchronous scheduling is now off
for refinement).

Push a part: `kaggle kernels push -p kaggle/p1_sft` (with the saminaislammim credentials). After a code
change: copy `v395/*.py` to `kaggle/code_dataset/` and `kaggle datasets version -p kaggle/code_dataset -m "..."`.

## Outputs (`/kaggle/working/v395/` in each kernel)

`data/` prepared rows and audit · `runs/` adapters and training metadata · `predictions/raw|scored/`
per-stage outputs · `reports/` `results_table.md/.csv`, `paired_tests.json`, `selection_p*.json`,
`refinement_*.json` (acceptance reasons, prefix-cache hit rate), `env.json`, `status_*.json`.

Selection rule everywhere: validation only (V3.9.4 composite weights, with the retrieval-proxy evidence
term replaced by NLI support). Test is generated only after the choice is written to disk.
