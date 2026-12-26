"""CLI for CAG+RAG self-refinement: vLLM on GPU 0, mDeBERTa NLI on GPU 1, one process.

python -m v395.refine_main --split validation --base <model> [--adapter <dir>] --tag final
"""
from __future__ import annotations

import argparse
import json
import os
import time

from . import config as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--refine_with_base", action="store_true",
                    help="critique and revise with the original model; the adapter only writes the drafts")
    ap.add_argument("--methods", default="sr0,sr1")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--nli_device", default="cuda:1")
    ap.add_argument("--bertscore", action="store_true", help="ignored; BERTScore is added by v395.score --rescore")
    args = ap.parse_args()
    t0 = time.time()

    from .data import read_jsonl
    from .gen import Generator, make_llm, prefix_cache_stats
    from .metrics import aggregate
    from .nli import NLIVerifier
    from .refine import load_checkpoint, run
    from .score import load_aggregates, save_aggregates, scored_path, write_records

    rows = read_jsonl(C.DATA_DIR / f"{args.split}.jsonl")
    if args.limit:
        rows = rows[: args.limit]
    llm = make_llm(args.base, gpu_util=C.VLLM_GPU_UTIL_WITH_NLI,
                   async_scheduling=False)  # possible cause of the P3 hang; unproven
    gen = Generator(llm)
    verifier = NLIVerifier(device=args.nli_device, batch_size=C.NLI_BATCH_WITH_VLLM)
    cache_before = prefix_cache_stats(llm)
    ckpt_dir = C.WORK / "refine_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ckpt_dir / f"{args.tag}_{args.split}.jsonl"
    already = len(load_checkpoint(ckpt))
    heartbeat = os.environ.get("V395_HEARTBEAT")

    def beat():
        if heartbeat:
            with open(heartbeat, "w") as fh:
                fh.write(str(time.time()))

    records = run(rows, gen, args.adapter, verifier, args.tag, methods=tuple(args.methods.split(",")),
                  checkpoint=ckpt, beat=beat,
                  **({"refine_adapter": None, "critique_tokens": 448} if args.refine_with_base else {}))
    cache_after = prefix_cache_stats(llm)
    del llm
    aggs = load_aggregates()
    for stage, recs in records.items():
        write_records(scored_path(stage, args.split), recs)
        aggs.setdefault(args.split, {})[stage] = aggregate(recs)
    save_aggregates(aggs)
    acceptance = {}
    for stage, recs in records.items():
        traces = [t for r in recs for t in (r.get("refinement_trace") or [])]
        if traces:
            reasons = {}
            for t in traces:
                key = t.get("reason") or t.get("status")
                reasons[key] = reasons.get(key, 0) + 1
            acceptance[stage] = {"changed": sum(bool(r.get("refinement_changed")) for r in recs), "n": len(recs),
                                 "round_outcomes": reasons}

    def delta(after, before, key):
        a, b = after.get(key), before.get(key)
        return (a - b) if (a is not None and b is not None) else None

    info = {"split": args.split, "tag": args.tag, "base": args.base,
            "refine_with_base": args.refine_with_base, "adapter": args.adapter, "n": len(rows),
            "rows_resumed_from_checkpoint": already,  # cache and timing figures cover only the other rows
            "seconds": round(time.time() - t0, 1), "nli_pairs_scored": verifier.pairs_scored,
            "prefix_cache_before": cache_before, "prefix_cache_after": cache_after,
            "refinement_prefix_cache_hit_rate": (
                delta(cache_after, cache_before, "vllm:prefix_cache_hits") /
                delta(cache_after, cache_before, "vllm:prefix_cache_queries"))
            if delta(cache_after, cache_before, "vllm:prefix_cache_queries") else None,
            "acceptance": acceptance,
            "aggregates": {s: aggs[args.split][s] for s in records}}
    (C.REPORT_DIR / f"refinement_{args.tag}_{args.split}.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("split", "n", "seconds", "refinement_prefix_cache_hit_rate", "acceptance")},
                     ensure_ascii=False, indent=1), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
