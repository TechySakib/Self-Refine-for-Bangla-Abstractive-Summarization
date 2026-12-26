"""V3.9.5 configuration: one place for every path, size and hyperparameter.

Values can be overridden with environment variables of the same name
(for example ``TRAIN_N=1000``), which the Kaggle part runners use for smoke runs.
"""
from __future__ import annotations

import os
from pathlib import Path

VERSION = "V3.9.5"


def _env(name, default, cast=str):
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    if cast is bool:
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return cast(value)


# ------------------------------------------------------------------ data
SEED = _env("SEED", 42, int)
# Change 3: at least 1,000 training articles (V3.9.4 used 224/64/64).
TRAIN_N = _env("TRAIN_N", 1200, int)
VAL_N = _env("VAL_N", 128, int)
TEST_N = _env("TEST_N", 256, int)  # the first 64 follow V3.9.4's seed-42 ordering of the test file
assert TRAIN_N >= 1000 or _env("ALLOW_SMALL_TRAIN", False, bool), "V3.9.5 requires at least 1,000 training articles"

# ------------------------------------------------------------------ models
BASE_MODEL_BNB = "unsloth/Qwen3-8B-bnb-4bit"   # same 4-bit NF4 checkpoint as V3.9.4
BASE_MODEL_FP16 = "Qwen/Qwen3-8B"              # 16-bit weights, used only to merge the SFT adapter for KL-GRPO
# Change 6: DeBERTa NLI replaces the Qwen3 claim verifier.
# The requested MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli is English-only (its tokenizer maps
# Bangla to [UNK]); the multilingual sibling from the same author is used by default and the
# English model stays selectable for comparison.
NLI_MODEL = _env("NLI_MODEL", "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7")
NLI_MODEL_ENGLISH = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
NLI_MAX_LENGTH = 512
NLI_BATCH = 32
NLI_ENTAIL_THRESHOLD = 0.50
NLI_CONTRA_THRESHOLD = 0.50
NLI_WINDOW_SENTENCES = 3            # SummaC-style premise windows over the full article
BERTSCORE_MODEL = "FacebookAI/xlm-roberta-large"  # canonical id of xlm-roberta-large (legacy alias 404s on HF xet)
# V3.9.4 used layer 24 (the last layer); there every stage scored about 0.987, so the metric could not
# separate systems. bert_score's tuned default layer for xlm-roberta-large is 17; it is the primary
# V3.9.5 BERTScore, and layer 24 is still reported for continuity with V3.9.4.
BERTSCORE_LAYERS = 17
BERTSCORE_LAYERS_V394 = 24

# ------------------------------------------------------------------ prompt budget (Qwen3 tokens)
# Measured on XL-Sum Bangla: about 7 Qwen3 tokens per Bangla word, median article 3.4k tokens,
# reference summary about 160 tokens (p95 about 250-300).
CAG_ARTICLE_TOKENS = _env("CAG_ARTICLE_TOKENS", 1700, int)   # preloaded, cached article block
RAG_TOKENS = _env("RAG_TOKENS", 420, int)                    # retrieved evidence block
RAG_TOP_K = 4
MAX_PROMPT_TOKENS = 2400                     # measured: mean 2,246, max 2,400 after exact fitting
MAX_COMPLETION_TOKENS = 320                  # val/test reference p95 about 240, max 302 tokens
MAX_SEQ_LENGTH = 2880                        # longest train target is 435 tokens; 2,400 + 435 + EOS fits
REFINE_EVIDENCE_TOKENS = 520                 # claim-specific RAG block in refinement prompts
REFINE_MAX_PROMPT_TOKENS = 3500
assert MAX_PROMPT_TOKENS + MAX_COMPLETION_TOKENS <= MAX_SEQ_LENGTH

# ------------------------------------------------------------------ LoRA / SFT (change 2: SFT is the main model)
LORA_R = 16
LORA_ALPHA = 32
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SFT_LR = _env("SFT_LR", 1e-4, float)          # V3.9.4 used 2e-6, far below the usual QLoRA range
SFT_EPOCHS = _env("SFT_EPOCHS", 2.0, float)
SFT_PER_DEVICE_BATCH = 1
SFT_GRAD_ACCUM = _env("SFT_GRAD_ACCUM", 8, int)  # global batch = 1 x 8 x 2 GPUs = 16
SFT_WARMUP_RATIO = 0.03
SFT_WEIGHT_DECAY = 0.0
SFT_CHECKPOINT_FRACTIONS = (0.25, 0.50, 0.75, 1.00)  # of total steps; four candidate checkpoints

# ------------------------------------------------------------------ GRPO (change 5: KL to the SFT policy)
GRPO_BETA = _env("GRPO_BETA", 0.04, float)     # DeepSeekMath GRPO value; V3.9.4 used beta = 0
GRPO_LR = _env("GRPO_LR", 5e-6, float)
GRPO_NUM_GENERATIONS = 4
GRPO_POOL = _env("GRPO_POOL", 512, int)        # prepared GRPO prompts (train articles not used for SFT)
GRPO_PROMPTS = _env("GRPO_PROMPTS", 256, int)  # prompts actually used (one epoch); set from measured step time
GRPO_PROMPTS_PER_STEP = _env("GRPO_PROMPTS_PER_STEP", 4, int)
GRPO_TEMPERATURE = 0.9
GRPO_TOP_P = 0.95
GRPO_EPSILON = 0.2
GRPO_CHECKPOINTS = 4
GRPO_VLLM_GPU_UTIL = _env("GRPO_VLLM_GPU_UTIL", 0.55, float)
# GRPO rollouts use Unsloth's own generation on both GPUs (DDP): vLLM rollouts must share the 4-bit
# training weights, and 4-bit vLLM on T4 was measured far slower than Unsloth's generation.
GRPO_FAST_INFERENCE = _env("GRPO_FAST_INFERENCE", 0, int)
GRPO_PER_DEVICE = _env("GRPO_PER_DEVICE", 2, int)

# ------------------------------------------------------------------ inference (change 4: vLLM)
# Measured on Kaggle 2x T4 (P0b): vLLM with the 4-bit bitsandbytes model reached only ~130 prompt tokens/s
# and ~25 generated tokens/s (Turing has no fast 4-bit kernels). vLLM therefore serves the 16-bit Qwen3-8B
# split over both T4s (tensor parallel 2) with the LoRA adapters applied on top.
VLLM_MODEL = BASE_MODEL_FP16
VLLM_TP = _env("VLLM_TP", 2, int)
VLLM_GPU_UTIL = _env("VLLM_GPU_UTIL", 0.85, float)
# Refinement shares the GPUs with mDeBERTa. Measured: vLLM uses ~1 GB more than its limit (CUDA graphs,
# context), so 0.78 left only ~2.2 GB and ran out of memory; 0.72 leaves ~3 GB and ~26k tokens of KV cache.
VLLM_GPU_UTIL_WITH_NLI = _env("VLLM_GPU_UTIL_WITH_NLI", 0.72, float)
NLI_BATCH_WITH_VLLM = 8
VLLM_MAX_MODEL_LEN = 4096                    # refinement prompts carry evidence and verifier feedback
VLLM_MAX_NUM_SEQS = 32
REPETITION_PENALTY = 1.04                    # same as V3.9.4 greedy decoding

# ------------------------------------------------------------------ refinement
MAX_REFINEMENT_ROUNDS = 2
REFINE_MICROBATCH = _env("REFINE_MICROBATCH", 8, int)         # articles processed together so their CAG prefix stays in the KV cache
SUPPORTED_CLAIM_PRESERVE_F1 = 0.62
# Watchdog: one P3 run hung inside vLLM with no error after 112 articles. Refinement is checkpointed after
# every micro-batch; if it makes no progress for this long, it is killed and resumed.
REFINE_STALL_SECONDS = _env("REFINE_STALL_SECONDS", 600, int)
REFINE_MAX_ATTEMPTS = _env("REFINE_MAX_ATTEMPTS", 5, int)

# ------------------------------------------------------------------ statistics
BOOTSTRAP_REPLICATES = 2000
PERMUTATION_REPLICATES = 5000

# ------------------------------------------------------------------ paths
KAGGLE = Path("/kaggle").exists()
WORK = Path(_env("V395_WORK", "/kaggle/working/v395" if KAGGLE else "v395_work"))
SCRATCH = Path(_env("V395_SCRATCH", "/tmp/v395" if KAGGLE else "v395_scratch"))
DATA_DIR = WORK / "data"
RUNS_DIR = WORK / "runs"
PRED_DIR = WORK / "predictions"
REPORT_DIR = WORK / "reports"
for _p in (WORK, DATA_DIR, RUNS_DIR, PRED_DIR, REPORT_DIR):
    _p.mkdir(parents=True, exist_ok=True)


def as_dict():
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in globals().items()
            if k.isupper() and not k.startswith("_")}
