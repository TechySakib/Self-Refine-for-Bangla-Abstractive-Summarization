# V3.9.5 - P0 environment smoke test (Kaggle, 2x Tesla T4).
# Checks every risky component of the V3.9.5 plan before the long runs:
#   S0 environment, S1 vLLM 0.26.0 + pinned Unsloth/TRL install (torch must stay 2.11.0),
#   S2 Unsloth 4-bit Qwen3-8B + LoRA save, S3 standalone vLLM (bnb-4bit, LoRA, prefix cache = CAG),
#   S4 mDeBERTa / DeBERTa NLI on Bangla, S5 two-GPU DDP SFT throughput,
#   S6 Unsloth fast_inference (vLLM) GRPO with KL beta>0 from a LOCAL 16-bit checkpoint.
# Each stage runs in its own subprocess so one failure does not hide the others.
import json, os, shutil, subprocess, sys, time
from pathlib import Path

W = Path("/kaggle/working/p0")
W.mkdir(parents=True, exist_ok=True)
RESULTS = {}


def save_results():
    (W / "results.json").write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False))


def run(name, cmd, env=None, timeout=3600):
    print(f"\n===== {name} =====", flush=True)
    start = time.time()
    full_env = dict(os.environ)
    full_env.update(env or {})
    with open(W / f"{name}.log", "w", encoding="utf-8") as log:
        proc = subprocess.Popen(["timeout", str(int(timeout))] + list(cmd), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, env=full_env, bufsize=1)
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        rc = proc.wait()
    result = {"rc": rc, "sec": round(time.time() - start, 1)}
    stage_json = W / f"{name}.json"
    if stage_json.exists():
        try:
            result["detail"] = json.loads(stage_json.read_text())
        except Exception as exc:  # keep going; record the parse problem
            result["detail_error"] = repr(exc)
    RESULTS[name] = result
    save_results()
    print(f"===== {name} finished rc={rc} in {result['sec']}s =====", flush=True)
    return rc


def write(name, source):
    path = W / name
    path.write_text(source, encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------- shared helper module for stages
COMMON = r'''
import json, re, os, unicodedata
from pathlib import Path
W = Path("/kaggle/working/p0")

def find_split(split):
    for p in Path("/kaggle/input").rglob(f"bengali_{split}.jsonl"):
        return p
    raise FileNotFoundError(split)

def load_rows(split, n):
    rows = []
    with open(find_split(split), encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) >= n:
                break
    return rows

def norm(t):
    t = unicodedata.normalize("NFKC", str(t or ""))
    return re.sub(r"\s+", " ", t).strip()

def sentences(text):
    parts = re.split(r"(?<=[।!?])\s+|(?<=[.!?])\s+", norm(text))
    return [p for p in parts if p.strip()]

SYSTEM = ("তুমি একজন নির্ভুল বাংলা সংবাদ-সারাংশ সহকারী। কেবল প্রদত্ত সংবাদের তথ্য ব্যবহার করবে। "
          "শেষে দেওয়া কাজ (TASK) অনুসরণ করবে এবং শুধু একটি বৈধ JSON object দেবে।")

def build_prompt(tok, row, cag_tokens=1700, rag_k=3, task="draft"):
    sents = sentences(row["text"])
    lines, used = [], 0
    for i, s in enumerate(sents):
        line = f"[S{i+1:03d}] {s}"
        n = len(tok(line, add_special_tokens=False)["input_ids"])
        if used + n > cag_tokens:
            break
        lines.append(line)
        used += n
    rest = sents[len(lines):]
    title_terms = set(re.findall(r"[\u0980-\u09FF]+", row.get("title", "")))
    scored = sorted(((len(title_terms & set(re.findall(r"[\u0980-\u09FF]+", s))), j, s) for j, s in enumerate(rest)), reverse=True)[:rag_k]
    rag = "\n".join(f"[S{len(lines)+j+1:03d}] {s}" for _, j, s in sorted(scored, key=lambda x: x[1]))
    article = "শিরোনাম: " + norm(row.get("title", "")) + "\nসংবাদ (CAG):\n" + "\n".join(lines)
    if task == "draft":
        tail = ("\n\nপ্রাসঙ্গিক অতিরিক্ত বাক্য (RAG):\n" + (rag or "(নেই)") +
                "\n\nTASK: সংবাদটির ১-২ বাক্যের তথ্যপূর্ণ বাংলা সারাংশ দাও। শুধু {\"summary\":\"...\"} JSON দাও।")
    else:
        tail = ("\n\nবর্তমান সারাংশ: " + norm(row.get("summary", "")) +
                "\n\nTASK: সারাংশটি সংবাদের সঙ্গে মিলিয়ে সংশোধন করো। শুধু {\"summary\":\"...\"} JSON দাও।")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": article + tail}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

def parse_summary(raw):
    raw = re.sub(r"<think>.*?</think>", "", str(raw or ""), flags=re.S).strip()
    i = raw.find("{")
    if i < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(raw[i:])
        return obj.get("summary") if isinstance(obj, dict) else None
    except Exception:
        return None

def dump(name, obj):
    (W / f"{name}.json").write_text(json.dumps(obj, indent=2, ensure_ascii=False))
'''
write("p0common.py", COMMON)

# ---------------------------------------------------------------- S0 environment
run("S0_env", ["bash", "-lc",
               "python -V; nvidia-smi; df -h / /tmp /kaggle/working 2>/dev/null; free -g; nproc; "
               "pip list 2>/dev/null | grep -i -E '^(torch|transformers|vllm|unsloth|trl|peft|bitsandbytes|xformers|triton|"
               "flashinfer|accelerate|datasets|sentencepiece|bert.score|numpy|huggingface.hub|tokenizers|protobuf) '"],
    timeout=300)

# ---------------------------------------------------------------- S1 install
INSTALL = r'''
import json, subprocess, sys, importlib.metadata as md
def ver(n):
    try: return md.version(n)
    except md.PackageNotFoundError: return None
before = {n: ver(n) for n in ["torch", "transformers", "triton", "bitsandbytes", "numpy", "trl", "peft", "accelerate"]}
r1 = subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--disable-pip-version-check",
                     "vllm==0.26.0"], capture_output=True, text=True)
print(r1.stdout[-6000:]); print(r1.stderr[-4000:])
r2 = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-cache-dir", "--disable-pip-version-check",
                     "unsloth==2026.12.3", "unsloth-zoo==2026.12.2", "trl==1.13.0", "bert-score==0.3.13"],
                    capture_output=True, text=True)
print(r2.stdout[-3000:]); print(r2.stderr[-3000:])
after = {n: ver(n) for n in ["torch", "transformers", "triton", "bitsandbytes", "numpy", "trl", "peft", "accelerate",
                             "vllm", "unsloth", "unsloth-zoo", "flashinfer-python", "xformers", "bert-score"]}
out = {"pip_vllm_rc": r1.returncode, "pip_unsloth_rc": r2.returncode, "before": before, "after": after,
       "torch_unchanged": before["torch"] == after["torch"]}
print(json.dumps(out, indent=2))
json.dump(out, open("/kaggle/working/p0/S1_install.json", "w"), indent=2)
'''
run("S1_install", [sys.executable, write("s1_install.py", INSTALL)], timeout=1500)

# ---------------------------------------------------------------- S2 Unsloth load + LoRA adapter (GPU 0)
UNSLOTH_LORA = r'''
import sys, time, json, torch
sys.path.insert(0, "/kaggle/working/p0")
from p0common import *
t0 = time.time()
from unsloth import FastLanguageModel
model, tok = FastLanguageModel.from_pretrained(model_name="unsloth/Qwen3-8B-bnb-4bit", max_seq_length=3072,
                                               dtype=None, load_in_4bit=True, device_map={"": 0})
load_sec = time.time() - t0
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=32, lora_dropout=0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=42)
model.save_pretrained(str(W / "lora_zero")); tok.save_pretrained(str(W / "lora_zero"))
rows = load_rows("val", 2)
prompt = build_prompt(tok, rows[0])
n_prompt = len(tok(prompt, add_special_tokens=False)["input_ids"])
FastLanguageModel.for_inference(model)
ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
t1 = time.time()
with torch.inference_mode():
    out = model.generate(**ids, max_new_tokens=200, do_sample=False)
gen = out[0][ids["input_ids"].shape[1]:]
text = tok.decode(gen, skip_special_tokens=True)
res = {"load_sec": round(load_sec, 1), "prompt_tokens": n_prompt, "hf_gen_tokens": int(gen.shape[0]),
       "hf_gen_sec": round(time.time() - t1, 1), "hf_text": text[:400], "parsed": parse_summary(text),
       "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
       "adapter_files": sorted(p.name for p in (W / "lora_zero").iterdir())}
print(json.dumps(res, indent=2, ensure_ascii=False)); dump("S2_unsloth_lora", res)
'''
run("S2_unsloth_lora", [sys.executable, write("s2_unsloth_lora.py", UNSLOTH_LORA)],
    env={"CUDA_VISIBLE_DEVICES": "0"}, timeout=1200)

# ---------------------------------------------------------------- S3 standalone vLLM (GPU 0)
VLLM_TEST = r'''
import sys, time, json, os, traceback
sys.path.insert(0, "/kaggle/working/p0")
from p0common import *
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
res = {}
base_kw = dict(model="unsloth/Qwen3-8B-bnb-4bit", quantization="bitsandbytes", dtype="half", max_model_len=4096,
               gpu_memory_utilization=0.88, enable_prefix_caching=True, enable_lora=True, max_lora_rank=16,
               max_loras=2, max_num_seqs=32, seed=42, disable_log_stats=False)
llm, errors = None, []
for extra in ({}, {"load_format": "bitsandbytes"}, {"enforce_eager": True}, {"load_format": "bitsandbytes", "enforce_eager": True}):
    try:
        t0 = time.time(); llm = LLM(**base_kw, **extra); res["init_sec"] = round(time.time() - t0, 1)
        res["init_extra"] = extra; break
    except Exception as exc:
        errors.append(f"{extra}: {type(exc).__name__}: {str(exc)[:800]}"); traceback.print_exc()
res["init_errors"] = errors
if llm is None:
    dump("S3_vllm", res); raise SystemExit(1)
tok = llm.get_tokenizer()
rows = load_rows("val", 32)
prompts = [build_prompt(tok, r) for r in rows]
res["prompt_tokens_mean"] = sum(len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts) / len(prompts)
greedy = SamplingParams(temperature=0.0, max_tokens=320, repetition_penalty=1.04, seed=42)
def metric_snapshot():
    try:
        snap = {}
        for m in llm.get_metrics():
            if "prefix_cache" in m.name or m.name.endswith("prompt_tokens") or "num_preemptions" in m.name:
                snap[m.name] = getattr(m, "value", None)
        return snap
    except Exception as exc:
        return {"error": repr(exc)}
res["metrics_start"] = metric_snapshot()
t0 = time.time(); outs = llm.generate(prompts, greedy); dt = time.time() - t0
gen_tok = sum(len(o.outputs[0].token_ids) for o in outs)
parsed = [parse_summary(o.outputs[0].text) for o in outs]
res.update({"draft_batch": len(prompts), "draft_sec": round(dt, 1), "draft_gen_tokens": gen_tok,
            "draft_tok_per_sec": round(gen_tok / dt, 1), "json_parse_rate": sum(p is not None for p in parsed) / len(parsed),
            "finish_reasons": [o.outputs[0].finish_reason for o in outs][:32], "sample": [o.outputs[0].text[:300] for o in outs[:3]]})
res["metrics_after_draft"] = metric_snapshot()
# CAG reuse: same article prefix, different task suffix
for r, p in zip(rows, parsed):
    r["summary"] = p or ""
ref_prompts = [build_prompt(tok, r, task="refine") for r in rows]
t0 = time.time(); outs2 = llm.generate(ref_prompts, greedy); res["refine_sec"] = round(time.time() - t0, 1)
res["metrics_after_refine"] = metric_snapshot()
# zero-init LoRA must reproduce the base output
try:
    lora = LoRARequest("zero", 1, str(W / "lora_zero"))
    outs3 = llm.generate(prompts[:8], greedy, lora_request=lora)
    res["lora_ok"] = True
    res["lora_equal_to_base"] = sum(a.outputs[0].text == b.outputs[0].text for a, b in zip(outs[:8], outs3)) / 8
except Exception as exc:
    traceback.print_exc(); res["lora_ok"] = False; res["lora_error"] = repr(exc)[:800]
# GRPO-style sampling n=4
samp = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=320, n=4, seed=42)
t0 = time.time(); outs4 = llm.generate(prompts[:16], samp); dt = time.time() - t0
res["n4_sec_16prompts"] = round(dt, 1)
res["n4_gen_tokens"] = sum(len(c.token_ids) for o in outs4 for c in o.outputs)
print(json.dumps(res, indent=2, ensure_ascii=False)); dump("S3_vllm", res)
'''
run("S3_vllm", [sys.executable, write("s3_vllm.py", VLLM_TEST)],
    env={"CUDA_VISIBLE_DEVICES": "0", "VLLM_USE_FLASHINFER_SAMPLER": "0", "TOKENIZERS_PARALLELISM": "false"},
    timeout=1800)

# ---------------------------------------------------------------- S4 NLI models on Bangla (GPU 1)
NLI_TEST = r'''
import sys, json, time, torch
sys.path.insert(0, "/kaggle/working/p0")
from p0common import dump
from transformers import AutoTokenizer, AutoModelForSequenceClassification
P1 = "ঢাকায় সোমবার এক সড়ক দুর্ঘটনায় পাঁচজন নিহত হয়েছেন।"
P2 = "সরকার নতুন শিক্ষানীতি ঘোষণা করেছে।"
pairs = [
    (P1, "ঢাকায় সড়ক দুর্ঘটনায় পাঁচজনের মৃত্যু হয়েছে।", "entailment"),
    (P1, "ঢাকায় সোমবার সড়ক দুর্ঘটনায় কেউ নিহত হননি।", "contradiction"),
    (P1, "ঢাকায় সোমবার এক সড়ক দুর্ঘটনায় বিশজন নিহত হয়েছেন।", "contradiction"),
    (P1, "দুর্ঘটনার জন্য চালককে গ্রেপ্তার করা হয়েছে।", "neutral"),
    (P2, "নতুন শিক্ষানীতি ঘোষণা করা হয়েছে।", "entailment"),
    (P2, "সরকার কোনো শিক্ষানীতি ঘোষণা করেনি।", "contradiction"),
    (P2, "শিক্ষানীতি নিয়ে শিক্ষকরা আন্দোলন করছেন।", "neutral"),
]
res = {}
for name in ["MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"]:
    r = {}
    try:
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSequenceClassification.from_pretrained(name).to("cuda:0").eval()
        r["load_sec"] = round(time.time() - t0, 1); r["id2label"] = model.config.id2label
        enc = tok([p for p, _, _ in pairs], [h for _, h, _ in pairs], return_tensors="pt", padding=True,
                  truncation="only_first", max_length=512).to("cuda:0")
        with torch.inference_mode():
            probs = model(**enc).logits.float().softmax(-1).cpu().tolist()
        labels = [model.config.id2label[i] for i in range(len(model.config.id2label))]
        preds = [labels[max(range(len(p)), key=p.__getitem__)] for p in probs]
        r["predictions"] = [{"gold": g, "pred": pr, "probs": [round(x, 3) for x in p]} for (_, _, g), pr, p in zip(pairs, preds, probs)]
        r["accuracy"] = sum(pr.lower().startswith(g[:4]) for (_, _, g), pr in zip(pairs, preds)) / len(pairs)
        ids = tok(P1 + " " + P2, add_special_tokens=False)["input_ids"]
        r["bangla_tokens"] = len(ids)
        r["bangla_unk_fraction"] = round(sum(i == tok.unk_token_id for i in ids) / max(1, len(ids)), 3)
        r["bangla_tokens_decoded"] = tok.convert_ids_to_tokens(ids)[:25]
        # speed: 256 pairs of realistic length
        long_p = (P1 + " ") * 12
        enc = tok([long_p] * 256, [pairs[0][1]] * 256, return_tensors="pt", padding=True, truncation="only_first", max_length=384).to("cuda:0")
        torch.cuda.synchronize(); t0 = time.time()
        with torch.inference_mode():
            for i in range(0, 256, 64):
                model(**{k: v[i:i+64] for k, v in enc.items()})
        torch.cuda.synchronize(); r["sec_256_pairs_fp32"] = round(time.time() - t0, 2)
        del model; torch.cuda.empty_cache()
    except Exception as exc:
        import traceback; traceback.print_exc(); r["error"] = repr(exc)[:800]
    res[name] = r
print(json.dumps(res, indent=2, ensure_ascii=False)); dump("S4_nli", res)
'''
run("S4_nli", [sys.executable, write("s4_nli.py", NLI_TEST)], env={"CUDA_VISIBLE_DEVICES": "1"}, timeout=900)

# ---------------------------------------------------------------- S5 two-GPU DDP SFT throughput
SFT_DDP = r'''
import os, sys, time, json, torch
sys.path.insert(0, "/kaggle/working/p0")
from p0common import *
LR = int(os.environ.get("LOCAL_RANK", "0")); torch.cuda.set_device(LR)
from unsloth import FastLanguageModel
from transformers import Trainer, TrainingArguments
model, tok = FastLanguageModel.from_pretrained(model_name="unsloth/Qwen3-8B-bnb-4bit", max_seq_length=2816,
                                               dtype=None, load_in_4bit=True, device_map={"": LR})
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=32, lora_dropout=0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=42)
rows = load_rows("train", 24)
items = []
for r in rows:
    p = tok(build_prompt(tok, r, cag_tokens=1900), add_special_tokens=False)["input_ids"]
    t = tok(json.dumps({"summary": norm(r["summary"])}, ensure_ascii=False), add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    items.append({"input_ids": p + t, "labels": [-100] * len(p) + t})
class DS(torch.utils.data.Dataset):
    def __len__(self): return len(items)
    def __getitem__(self, i): return items[i]
def collate(b):
    m = max(len(x["input_ids"]) for x in b); pad = tok.pad_token_id or tok.eos_token_id
    ids = torch.full((len(b), m), pad); lab = torch.full((len(b), m), -100); att = torch.zeros((len(b), m), dtype=torch.long)
    for i, x in enumerate(b):
        n = len(x["input_ids"]); ids[i, :n] = torch.tensor(x["input_ids"]); lab[i, :n] = torch.tensor(x["labels"]); att[i, :n] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}
args = TrainingArguments(output_dir="/kaggle/working/p0/sft_tmp", per_device_train_batch_size=1, gradient_accumulation_steps=2,
                         max_steps=6, learning_rate=1e-4, warmup_steps=1, lr_scheduler_type="cosine", fp16=True, bf16=False,
                         logging_steps=1, report_to="none", save_strategy="no", remove_unused_columns=False,
                         optim="adamw_8bit", ddp_find_unused_parameters=False, dataloader_pin_memory=False, seed=42)
trainer = Trainer(model=model, args=args, train_dataset=DS(), data_collator=collate)
torch.cuda.synchronize(); t0 = time.time(); trainer.train(); torch.cuda.synchronize(); dt = time.time() - t0
seq_tokens = sum(len(x["input_ids"]) for x in items) / len(items)
res = {"rank": LR, "world": int(os.environ.get("WORLD_SIZE", "1")), "train_sec_6_steps": round(dt, 1),
       "mean_seq_tokens": round(seq_tokens, 1), "examples_processed_per_rank": 12,
       "tokens_per_sec_per_gpu": round(12 * seq_tokens / dt, 1),
       "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
       "log": [x for x in trainer.state.log_history][-8:]}
print(json.dumps(res, indent=2))
if LR == 0: dump("S5_sft_ddp", res)
'''
run("S5_sft_ddp", ["torchrun", "--standalone", "--nproc_per_node", "2", write("s5_sft_ddp.py", SFT_DDP)],
    timeout=1800)

# ---------------------------------------------------------------- S6 Unsloth fast_inference GRPO with KL (GPU 0)
GRPO_VLLM = r'''
import os, sys, time, json, inspect, shutil, traceback
sys.path.insert(0, "/kaggle/working/p0")
from p0common import *
res = {}
# choose the disk with most free space for a 16 GB fp16 checkpoint (stands in for the merged SFT model)
cands = [d for d in ["/tmp", "/kaggle/tmp", "/root"] if os.path.isdir(d)]
free = {d: shutil.disk_usage(d).free / 2**30 for d in cands}
res["free_gb"] = {k: round(v, 1) for k, v in free.items()}
target = max(free, key=free.get)
local_dir = os.path.join(target, "qwen3_8b_fp16")
mode = os.environ.get("S6_MODE", "local16")
if mode == "local16":
    from huggingface_hub import snapshot_download
    t0 = time.time()
    snapshot_download("Qwen/Qwen3-8B", local_dir=local_dir,
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json", "tokenizer*"])
    res["download_sec"] = round(time.time() - t0, 1)
    model_name = local_dir
else:
    model_name = "unsloth/Qwen3-8B-bnb-4bit"
res["model_name"] = model_name
from unsloth import FastLanguageModel
import torch
t0 = time.time()
model, tok = FastLanguageModel.from_pretrained(model_name=model_name, max_seq_length=2816, load_in_4bit=True,
                                               fast_inference=True, max_lora_rank=16,
                                               gpu_memory_utilization=float(os.environ.get("S6_GPU_UTIL", "0.55")))
res["load_sec"] = round(time.time() - t0, 1)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=32, lora_dropout=0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=42)
from datasets import Dataset
rows = load_rows("train", 12)
ds = Dataset.from_list([{"prompt": build_prompt(tok, r, cag_tokens=1900), "reference_summary": norm(r["summary"])} for r in rows])
res["prompt_tokens_mean"] = sum(len(tok(x, add_special_tokens=False)["input_ids"]) for x in ds["prompt"]) / len(ds)
def reward(completions, reference_summary=None, **kw):
    out = []
    for c, ref in zip(completions, reference_summary):
        text = c if isinstance(c, str) else str(c)
        s = parse_summary(text)
        if s is None:
            out.append(-0.2); continue
        a, b = set(re.findall(r"[\u0980-\u09FF]+", s)), set(re.findall(r"[\u0980-\u09FF]+", ref))
        out.append(2 * len(a & b) / max(1, len(a) + len(b)))
    return out
from trl import GRPOConfig, GRPOTrainer
kw = dict(output_dir="/kaggle/working/p0/grpo_tmp", learning_rate=5e-6, beta=0.04, num_generations=4,
          per_device_train_batch_size=4, gradient_accumulation_steps=1, max_steps=3, max_prompt_length=2496,
          max_completion_length=320, temperature=0.9, top_p=0.95, logging_steps=1, report_to="none",
          save_strategy="no", fp16=True, bf16=False, optim="adamw_8bit", seed=42,
          loss_type="dapo", epsilon=0.2, scale_rewards="group", mask_truncated_completions=True)
sig = set(inspect.signature(GRPOConfig.__init__).parameters)
res["dropped_config_keys"] = sorted(k for k in kw if k not in sig)
args = GRPOConfig(**{k: v for k, v in kw.items() if k in sig})
res["config_beta"] = getattr(args, "beta", None)
trainer = GRPOTrainer(model=model, processing_class=tok, reward_funcs=[reward], args=args, train_dataset=ds)
res["use_vllm"] = getattr(trainer.args, "use_vllm", None); res["vllm_mode"] = getattr(trainer.args, "vllm_mode", None)
res["llm_shared"] = bool(getattr(getattr(trainer, "llm", None), "shared_weights", False))
torch.cuda.synchronize(); t0 = time.time(); trainer.train(); torch.cuda.synchronize()
res["train_sec_3_steps"] = round(time.time() - t0, 1)
res["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
res["log"] = trainer.state.log_history[-4:]
print(json.dumps(res, indent=2, ensure_ascii=False)); dump("S6_grpo_" + mode, res)
'''
s6 = write("s6_grpo_vllm.py", GRPO_VLLM)
rc = run("S6_grpo_local16", [sys.executable, s6], env={"CUDA_VISIBLE_DEVICES": "0", "S6_MODE": "local16"}, timeout=2700)
if rc != 0:
    run("S6_grpo_local16_standby", [sys.executable, s6],
        env={"CUDA_VISIBLE_DEVICES": "0", "S6_MODE": "local16", "UNSLOTH_VLLM_STANDBY": "1", "S6_GPU_UTIL": "0.9"},
        timeout=2400)
    run("S6_grpo_bnb", [sys.executable, s6], env={"CUDA_VISIBLE_DEVICES": "0", "S6_MODE": "bnb"}, timeout=1800)

print("\n\n===== P0 SUMMARY =====")
print(json.dumps({k: {"rc": v["rc"], "sec": v["sec"]} for k, v in RESULTS.items()}, indent=2))
save_results()
for junk in ["sft_tmp", "grpo_tmp"]:
    shutil.rmtree(W / junk, ignore_errors=True)
