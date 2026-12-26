"""vLLM inference (change 4): batched generation with automatic prefix caching (the CAG cache)
and LoRA adapters served on the same 4-bit base model that was used for training.

CLI:  python -m v395.gen --jobs jobs.json
jobs.json = {"base": "<model or merged dir>", "jobs": [
   {"stage": "...", "split": "validation|test", "adapter": null|"<dir>", "context_mode": "cag_rag",
    "out": "<raw jsonl>", "limit": null}, ...]}
Each raw line: id, stage, raw_output, finish_reason, prompt_tokens, completion_tokens, retried.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

from . import config as C


def make_llm(model, quantization=None, enable_lora=True, max_loras=4, gpu_util=None,
             max_model_len=None, seed=None, tp=None, async_scheduling=None):
    """16-bit model, tensor parallel over both T4s, prefix caching (CAG cache), LoRA adapters."""
    from vllm import LLM
    kw = dict(model=model, dtype="half", max_model_len=max_model_len or C.VLLM_MAX_MODEL_LEN,
              gpu_memory_utilization=gpu_util or C.VLLM_GPU_UTIL, enable_prefix_caching=True,
              max_num_seqs=C.VLLM_MAX_NUM_SEQS, seed=C.SEED if seed is None else seed, disable_log_stats=False,
              tensor_parallel_size=tp or C.VLLM_TP)
    if kw["tensor_parallel_size"] > 1:
        kw["disable_custom_all_reduce"] = True  # T4s are connected over PCIe
    if async_scheduling is not None:
        kw["async_scheduling"] = async_scheduling
    if quantization:
        kw["quantization"] = quantization
    if enable_lora:
        kw.update(enable_lora=True, max_lora_rank=C.LORA_R, max_loras=max_loras)
    errors = []
    for extra in ({}, {"load_format": "bitsandbytes"} if quantization == "bitsandbytes" else None, {"enforce_eager": True}):
        if extra is None:
            continue
        try:
            llm = LLM(**kw, **extra)
            llm._v395_init = {"kwargs": {k: str(v) for k, v in {**kw, **extra}.items()}, "errors": errors}
            return llm
        except Exception as exc:  # retry with the next known-good variant
            errors.append(f"{extra}: {type(exc).__name__}: {str(exc)[:600]}")
            traceback.print_exc()
    raise RuntimeError("vLLM could not be initialised: " + " | ".join(errors))


def prefix_cache_stats(llm):
    stats = {}
    try:
        for m in llm.get_metrics():
            if "prefix_cache" in m.name or m.name in ("vllm:prompt_tokens", "vllm:generation_tokens"):
                stats[m.name] = getattr(m, "value", None)
    except Exception as exc:
        stats["error"] = repr(exc)[:300]
    q, h = stats.get("vllm:prefix_cache_queries"), stats.get("vllm:prefix_cache_hits")
    if q:
        stats["prefix_cache_hit_rate"] = h / q
    return stats


class Generator:
    def __init__(self, llm):
        from vllm import SamplingParams
        self.llm = llm
        self.SamplingParams = SamplingParams
        self._lora_ids = {}

    def lora(self, adapter_dir):
        if not adapter_dir:
            return None
        from vllm.lora.request import LoRARequest
        key = str(adapter_dir)
        if key not in self._lora_ids:
            self._lora_ids[key] = len(self._lora_ids) + 1
        return LoRARequest(f"adapter{self._lora_ids[key]}", self._lora_ids[key], key)

    def greedy(self, prompts, adapter=None, max_tokens=C.MAX_COMPLETION_TOKENS, retry_tokens=448):
        """Greedy decoding (V3.9.4 settings); outputs cut by the token cap are retried once with a
        larger budget, as V3.9.4 did."""
        sp = self.SamplingParams(temperature=0.0, max_tokens=max_tokens, repetition_penalty=C.REPETITION_PENALTY,
                                 seed=C.SEED)
        outs = self.llm.generate(prompts, sp, lora_request=self.lora(adapter), use_tqdm=False)
        res = [{"raw_output": o.outputs[0].text, "finish_reason": o.outputs[0].finish_reason,
                "prompt_tokens": len(o.prompt_token_ids), "completion_tokens": len(o.outputs[0].token_ids),
                "retried": False} for o in outs]
        redo = [i for i, r in enumerate(res) if r["finish_reason"] == "length"]
        if redo and retry_tokens > max_tokens:
            sp2 = self.SamplingParams(temperature=0.0, max_tokens=retry_tokens,
                                      repetition_penalty=C.REPETITION_PENALTY, seed=C.SEED)
            outs2 = self.llm.generate([prompts[i] for i in redo], sp2, lora_request=self.lora(adapter), use_tqdm=False)
            for i, o in zip(redo, outs2):
                res[i] = {"raw_output": o.outputs[0].text, "finish_reason": o.outputs[0].finish_reason,
                          "prompt_tokens": len(o.prompt_token_ids), "completion_tokens": len(o.outputs[0].token_ids),
                          "retried": True}
        return res


def load_rows(split, limit=None):
    from .data import read_jsonl
    rows = read_jsonl(C.DATA_DIR / f"{split}.jsonl")
    return rows[:limit] if limit else rows


def run_jobs(spec):
    t0 = time.time()
    llm = make_llm(spec["base"], quantization=spec.get("quantization"), gpu_util=spec.get("gpu_util"))
    gen = Generator(llm)
    builder = None
    summary = {"base": spec["base"], "init": getattr(llm, "_v395_init", {}), "jobs": []}
    for job in spec["jobs"]:
        jt = time.time()
        rows = load_rows(job["split"], job.get("limit"))
        mode = job.get("context_mode", "cag_rag")
        if mode == "cag_rag":
            prompts = [r["prompt"] for r in rows]
        else:
            if builder is None:
                from .prompts import PromptBuilder
                builder = PromptBuilder(llm.get_tokenizer())
            prompts = [builder.build_draft(r["title"], r["source_rows"], mode=mode)["prompt"] for r in rows]
        outs = gen.greedy(prompts, adapter=job.get("adapter"))
        out = Path(job["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for r, o in zip(rows, outs):
                fh.write(json.dumps({"id": r["id"], "split": job["split"], "stage": job["stage"],
                                     "context_mode": mode, "adapter": job.get("adapter"), **o},
                                    ensure_ascii=False) + "\n")
        info = {"stage": job["stage"], "split": job["split"], "n": len(rows), "sec": round(time.time() - jt, 1),
                "gen_tokens": sum(o["completion_tokens"] for o in outs),
                "capped": sum(o["finish_reason"] == "length" for o in outs),
                "retried": sum(o["retried"] for o in outs), "prefix_cache": prefix_cache_stats(llm)}
        summary["jobs"].append(info)
        print(json.dumps(info, ensure_ascii=False), flush=True)
    summary["total_sec"] = round(time.time() - t0, 1)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--summary_out", default=None)
    args = ap.parse_args()
    spec = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
    summary = run_jobs(spec)
    out = Path(args.summary_out or (Path(args.jobs).with_suffix(".summary.json")))
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    os._exit(0)  # vLLM worker processes can keep the interpreter alive after completion


if __name__ == "__main__":
    main()
