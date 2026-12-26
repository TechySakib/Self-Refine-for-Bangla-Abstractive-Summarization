"""Final tables and statistics from scored prediction files.

Outputs (REPORT_DIR): results_table.md / .csv, stage_aggregates.json, paired_tests.json / .md,
v394_locked64_table.md (the 64 V3.9.4 locked-test articles), context_ablation.md.
Tables are generated from the scored JSONL files, never typed by hand.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from . import config as C
from .data import read_jsonl
from .metrics import aggregate, compare_stages, fmt

COLS = [("n", "n", 0), ("rouge1", "R-1", 4), ("rouge2", "R-2", 4), ("rougeL", "R-L", 4), ("charF6", "chrF", 2),
        ("bertscore_f1", "BERTScore-F1 (L17)", 4), ("bertscore_f1_l24", "BERTScore-F1 (L24, V3.9.4)", 4),
        ("nli_support_rate", "NLI support", 3), ("nli_contradiction_rate", "NLI contra", 3),
        ("nli_faithfulness", "NLI faith", 3), ("raw_json_valid", "JSON ok", 3), ("summary_valid", "valid", 3),
        ("numeric_fidelity", "numeric", 3), ("summary_words", "words", 1), ("selection_score", "sel. score", 4)]


def load_stage(path):
    return read_jsonl(path)


def table(aggs, stages, title):
    lines = [f"### {title}", "", "| stage | " + " | ".join(c[1] for c in COLS) + " |",
             "|---|" + "---|" * len(COLS)]
    for st in stages:
        a = aggs.get(st)
        if not a:
            continue
        lines.append(f"| {st} | " + " | ".join(fmt(a.get(k), nd) if k != "n" else str(a.get("n")) for k, _, nd in COLS) + " |")
    return "\n".join(lines) + "\n"


def build(scored_dir=None, out_dir=None, comparisons=None, v394_test_ids=None):
    scored_dir = Path(scored_dir or C.PRED_DIR / "scored")
    out_dir = Path(out_dir or C.REPORT_DIR)
    recs = {}
    for f in sorted(scored_dir.glob("*__*.jsonl")):
        stage, split = f.stem.split("__")
        recs[(stage, split)] = load_stage(f)
    aggs = {}
    for (stage, split), rs in recs.items():
        aggs.setdefault(split, {})[stage] = aggregate(rs)
    (out_dir / "stage_aggregates.json").write_text(json.dumps(aggs, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [f"# {C.VERSION} results (generated)", ""]
    for split in ("validation", "test"):
        if split in aggs:
            md.append(table(aggs[split], sorted(aggs[split]), f"{split} (n per stage shown)"))
    # V3.9.4 locked 64: the first 64 test rows are exactly the V3.9.4 locked-test articles.
    test_rows = read_jsonl(C.DATA_DIR / "test.jsonl") if (C.DATA_DIR / "test.jsonl").exists() else []
    ids64 = set(v394_test_ids or [r["id"] for r in test_rows[:64]])
    sub = {stage: aggregate([r for r in rs if r["id"] in ids64]) for (stage, split), rs in recs.items()
           if split == "test"}
    if sub:
        md.append(table(sub, sorted(sub), "test - the 64 V3.9.4 locked-test articles only"))
    with (out_dir / "results_table.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "stage"] + [c[0] for c in COLS])
        for split, st in aggs.items():
            for stage, a in sorted(st.items()):
                w.writerow([split, stage] + [a.get(k) for k, _, _ in COLS])
        for stage, a in sorted(sub.items()):
            w.writerow(["test_v394_locked64", stage] + [a.get(k) for k, _, _ in COLS])

    tests = []
    for base, other, split in (comparisons or []):
        if (base, split) in recs and (other, split) in recs:
            tests += compare_stages(recs[(base, split)], recs[(other, split)], f"{other} vs {base} ({split})")
    (out_dir / "paired_tests.json").write_text(json.dumps(tests, indent=2), encoding="utf-8")
    if tests:
        md += ["### Paired tests (difference = second minus first; bootstrap 95% CI; sign-flip permutation p; BH q within each comparison)",
               "", "| comparison | metric | n | mean A | mean B | diff | 95% CI | p | q |", "|---|---|---|---|---|---|---|---|---|"]
        for t in tests:
            md.append(f"| {t['comparison']} | {t['metric']} | {t['n_paired']} | {fmt(t['mean_a'])} | {fmt(t['mean_b'])} | "
                      f"{fmt(t['diff'])} | [{fmt(t['ci95'][0])}, {fmt(t['ci95'][1])}] | {fmt(t['p_perm'])} | {fmt(t['q_bh'])} |")
    md.append("\nNotes: ROUGE uses the V3.9.4 Bengali metric tokenizer (0-1). chrF is char_fbeta beta=2 x 100. "
              "BERTScore uses xlm-roberta-large; layer 17 is bert_score's default for that model, layer 24 repeats the "
              "V3.9.4 setting. NLI columns come from " + C.NLI_MODEL + " (automatic proxy, not human judgement). "
              "Validation was used for every selection; test was not.")
    (out_dir / "results_table.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return aggs
