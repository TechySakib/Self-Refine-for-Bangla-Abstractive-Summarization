"""Prepare the V3.9.5 train / validation / locked-test subsets (change 3: >= 1,000 train articles).

The eligibility filter and the seeded shuffles reproduce V3.9.4 exactly (train seed 42, val 43,
test 44, cross-split duplicate articles removed), so the first 224 / 64 / 64 rows of each list
are the V3.9.4 rows and the larger V3.9.5 subsets extend them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

from . import config as C
from .prompts import PromptBuilder
from .v394_helpers import (clean_article_text_with_meta, make_sentence_rows, make_sft_target,
                           normalize_text)


def iter_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def article_text(row):
    for key in ("text_raw", "text", "article", "document"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def reference_text(row):
    for key in ("reference_summary", "summary"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def find_xlsum_dir(explicit=None):
    candidates = [Path(explicit)] if explicit else []
    candidates += [Path("/kaggle/input")]
    for root in candidates:
        if not root.exists():
            continue
        if (root / "bengali_train.jsonl").is_file():
            return root
        for p in sorted(root.rglob("bengali_train.jsonl")):
            if all((p.parent / f"bengali_{s}.jsonl").is_file() for s in ("val", "test")):
                return p.parent
    raise FileNotFoundError("bengali_{train,val,test}.jsonl not found; attach nusratjmim/xslumdata")


def article_hashes(path):
    hashes = []
    for row in iter_jsonl(path):
        cleaned, _ = clean_article_text_with_meta(article_text(row))
        if cleaned:
            hashes.append(hashlib.sha256(cleaned.encode("utf-8")).hexdigest())
    return set(hashes)


def eligible_rows(path, exclude_hashes=None):
    """V3.9.4 prepare_claim_rows eligibility, in file order."""
    rows, skipped, seen = [], [], set()
    for idx, row in enumerate(iter_jsonl(path), 1):
        rid = str(row.get("id") or f"{Path(path).stem}:{idx}")
        title = normalize_text(row.get("title", ""))
        article, cleaning_meta = clean_article_text_with_meta(article_text(row))
        h = hashlib.sha256(article.encode("utf-8")).hexdigest()
        if exclude_hashes and h in exclude_hashes:
            skipped.append({"id": rid, "reason": "cross_split_duplicate_article"}); continue
        if h in seen:
            skipped.append({"id": rid, "reason": "duplicate_article_within_split"}); continue
        seen.add(h)
        reference = reference_text(row)
        if not title or not article or not reference:
            skipped.append({"id": rid, "reason": "missing_title_clean_article_or_reference"}); continue
        source_rows = make_sentence_rows(article)
        if not source_rows:
            skipped.append({"id": rid, "reason": "no_sentences_after_cleaning"}); continue
        rows.append({"id": rid, "title": title, "reference_summary": normalize_text(reference),
                     "source_rows": source_rows, "article_hash": h,
                     "clean_article_word_count": len(article.split()),
                     "reference_word_count": len(reference.split()),
                     "article_cleaning_removed": cleaning_meta["removed_count"]})
    return rows, skipped


def select(rows, limit, seed):
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    return rows[:limit]


def finalize(rows, builder, split):
    out = []
    for r in rows:
        built = builder.build_draft(r["title"], r["source_rows"], mode="cag_rag")
        if built["prompt_tokens"] > C.MAX_PROMPT_TOKENS:
            raise RuntimeError(f"{r['id']}: prompt {built['prompt_tokens']} > {C.MAX_PROMPT_TOKENS}")
        target = make_sft_target(r)
        rec = {**r, **{k: v for k, v in built.items() if k != "cag_prefix_text"},
               "split": split, "sft_target": target,
               "sft_target_tokens": builder.n_tokens(target) if target else None,
               "article_sentences_json": json.dumps(r["source_rows"], ensure_ascii=False)}
        out.append(rec)
    return out


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    return list(iter_jsonl(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsum_dir", default=None)
    ap.add_argument("--tokenizer", default=C.BASE_MODEL_BNB)
    ap.add_argument("--out", default=str(C.DATA_DIR))
    args = ap.parse_args()
    from transformers import AutoTokenizer

    t0 = time.time()
    xdir = find_xlsum_dir(args.xlsum_dir)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    builder = PromptBuilder(tok)
    paths = {s: xdir / f"bengali_{s}.jsonl" for s in ("train", "val", "test")}
    hashes = {s: article_hashes(p) for s, p in paths.items()}
    val_dup = hashes["train"] & hashes["val"]
    test_dup = (hashes["train"] | hashes["val"]) & hashes["test"]

    train_all, train_skip = eligible_rows(paths["train"])
    val_all, val_skip = eligible_rows(paths["val"], val_dup)
    test_all, test_skip = eligible_rows(paths["test"], test_dup)
    shuffled_train = select(train_all, C.TRAIN_N + C.GRPO_POOL, C.SEED)
    splits = {
        "train": finalize(shuffled_train[:C.TRAIN_N], builder, "train"),
        # GRPO prompts: the next articles of the same seeded shuffle, disjoint from the SFT set, so the
        # RL stage does not sample on articles whose references the SFT model has memorised.
        "grpo": finalize(shuffled_train[C.TRAIN_N:C.TRAIN_N + C.GRPO_POOL], builder, "grpo"),
        "validation": finalize(select(val_all, C.VAL_N, C.SEED + 1), builder, "validation"),
        "test": finalize(select(test_all, C.TEST_N, C.SEED + 2), builder, "test"),
    }
    ids = {k: {r["id"] for r in v} for k, v in splits.items()}
    names = list(ids)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not (ids[a] & ids[b]), f"split ID overlap: {a} / {b}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        write_jsonl(out / f"{name}.jsonl", rows)

    def stats(rows, key):
        xs = sorted(r[key] for r in rows if r.get(key) is not None)
        return {"mean": round(sum(xs) / len(xs), 1), "p50": xs[len(xs) // 2], "p95": xs[int(0.95 * (len(xs) - 1))],
                "max": xs[-1]} if xs else None

    audit = {
        "version": C.VERSION, "xlsum_dir": str(xdir), "tokenizer": args.tokenizer,
        "sizes": {k: len(v) for k, v in splits.items()},
        "eligible": {"train": len(train_all), "validation": len(val_all), "test": len(test_all)},
        "v394_prefix_note": "first 224/64/64 rows of train/validation/test are the V3.9.4 subsets (same seeds)",
        "skipped_counts": {"train": len(train_skip), "validation": len(val_skip), "test": len(test_skip)},
        "cross_split_duplicates_removed": {"validation": len(val_dup), "test": len(test_dup)},
        "seeds": {"train": C.SEED, "validation": C.SEED + 1, "test": C.SEED + 2},
        "prompt_tokens": {k: stats(v, "prompt_tokens") for k, v in splits.items()},
        "sft_target_tokens": {k: stats(v, "sft_target_tokens") for k, v in splits.items()},
        "cag_truncated_fraction": {k: round(sum(r["cag_truncated"] for r in v) / len(v), 3) for k, v in splits.items()},
        "missing_sft_target": {k: sum(r["sft_target"] is None for r in v) for k, v in splits.items()},
        "budgets": {"CAG_ARTICLE_TOKENS": C.CAG_ARTICLE_TOKENS, "RAG_TOKENS": C.RAG_TOKENS,
                    "MAX_PROMPT_TOKENS": C.MAX_PROMPT_TOKENS, "MAX_COMPLETION_TOKENS": C.MAX_COMPLETION_TOKENS},
        "seconds": round(time.time() - t0, 1),
    }
    (out / "data_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
