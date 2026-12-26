"""Score raw generations: parsing, validity, ROUGE-1/2/L, chrF, V3.9.4 evidence linking,
mDeBERTa NLI verification and (optionally) BERTScore.

CLI: python -m v395.score --raw a.jsonl b.jsonl --device cuda:0 [--bertscore]
Writes <PRED_DIR>/scored/<stage>__<split>.jsonl and merges aggregates into
<REPORT_DIR>/aggregates.json.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from . import config as C
from .data import read_jsonl
from .metrics import add_bertscore, aggregate, score_output

SCORED_DIR = C.PRED_DIR / "scored"
AGG_PATH = C.REPORT_DIR / "aggregates.json"


def scored_path(stage, split):
    return SCORED_DIR / f"{stage}__{split}.jsonl"


def load_aggregates():
    return json.loads(AGG_PATH.read_text(encoding="utf-8")) if AGG_PATH.exists() else {}


def save_aggregates(aggs):
    AGG_PATH.write_text(json.dumps(aggs, indent=2, ensure_ascii=False), encoding="utf-8")


def write_records(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def score_files(raw_paths, device="cuda:0", bertscore=False, verifier=None):
    from .nli import NLIVerifier
    verifier = verifier or NLIVerifier(device=device)
    rows_by_split = {}
    out = {}
    for raw_path in raw_paths:
        t0 = time.time()
        raws = read_jsonl(raw_path)
        if not raws:
            continue
        split = raws[0]["split"]
        if split not in rows_by_split:
            rows_by_split[split] = {r["id"]: r for r in read_jsonl(C.DATA_DIR / f"{split}.jsonl")}
        rows = rows_by_split[split]
        stage = raws[0]["stage"]
        recs = [score_output(rows[x["id"]], x["raw_output"], verifier, stage,
                             hit_cap=x.get("finish_reason") == "length", prompt_tokens=x.get("prompt_tokens"),
                             completion_tokens=x.get("completion_tokens"),
                             extra={"context_mode": x.get("context_mode"), "adapter": x.get("adapter")})
                for x in raws]
        out[(stage, split)] = recs
        print(f"scored {stage}/{split}: {len(recs)} in {time.time() - t0:.1f}s", flush=True)
    if bertscore and out:
        flat = [r for recs in out.values() for r in recs]
        add_bertscore(flat, device=device)
    aggs = load_aggregates()
    for (stage, split), recs in out.items():
        write_records(scored_path(stage, split), recs)
        aggs.setdefault(split, {})[stage] = aggregate(recs)
        print(stage, split, json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                        for k, v in aggs[split][stage].items()}), flush=True)
    save_aggregates(aggs)
    return out


def rescore_bertscore(scored_paths, device="cuda:0"):
    """Add BERTScore to already scored files (used after refinement, when vLLM has released the GPUs)."""
    groups = {Path(p): read_jsonl(p) for p in scored_paths}
    flat = [r for recs in groups.values() for r in recs]
    add_bertscore(flat, device=device)
    aggs = load_aggregates()
    for path, recs in groups.items():
        write_records(path, recs)
        stage, split = path.stem.split("__")
        aggs.setdefault(split, {})[stage] = aggregate(recs)
    save_aggregates(aggs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="+", default=None)
    ap.add_argument("--rescore", nargs="+", default=None, help="scored files that only need BERTScore")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--bertscore", action="store_true")
    args = ap.parse_args()
    if args.raw:
        score_files(args.raw, device=args.device, bertscore=args.bertscore)
    if args.rescore:
        rescore_bertscore(args.rescore, device=args.device)
    os._exit(0)


if __name__ == "__main__":
    main()
