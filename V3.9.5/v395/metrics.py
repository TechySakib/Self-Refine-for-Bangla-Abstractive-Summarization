"""Per-summary scoring, stage aggregation, checkpoint-selection score and paired statistics."""
from __future__ import annotations

import math
import random
import re
import statistics

from . import config as C
from .prompts import LEAKAGE_PATTERN
from .v394_helpers import (char_fbeta, link_summary_evidence, normalize_text, overlap_f1,
                           parse_summary_output_recover, rouge_l_score, summary_complete,
                           summary_language_quality_valid)


def language_quality(text):
    """V3.9.4 integrity check plus the V3.9.5 prompt-header leakage patterns."""
    result = summary_language_quality_valid(text)
    if text and re.search(LEAKAGE_PATTERN, text):
        result["reasons"] = list(result["reasons"]) + ["v395_prompt_header_leakage"]
        result["valid"] = False
    return result


def score_output(row, raw_output, verifier, stage, hit_cap=False, prompt_tokens=None, completion_tokens=None,
                 extra=None):
    """Score one generated output the way V3.9.4 did, plus NLI verification and ROUGE-2."""
    parsed = parse_summary_output_recover(raw_output)
    summary = normalize_text(parsed.get("summary", ""))
    structural = bool(summary_complete(summary))
    quality = language_quality(summary)
    linked = link_summary_evidence(summary, row["source_rows"])
    verification = verifier.verify(summary, row["source_rows"]) if verifier is not None else None
    ref = row["reference_summary"]
    rec = {
        "id": row["id"], "split": row.get("split"), "stage": stage,
        "summary": summary, "reference_summary": ref, "raw_output": raw_output,
        "raw_json_valid": bool(parsed.get("raw_json_valid", parsed.get("json_valid", False))),
        "recovered_json": bool(parsed.get("recovered", False)),
        "structural_valid": structural,
        "language_quality_valid": bool(quality["valid"]),
        "language_quality_reasons": quality["reasons"],
        "summary_valid": bool(structural and quality["valid"]),
        "hit_completion_cap": bool(hit_cap),
        "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
        "rouge1": overlap_f1(summary, ref, 1) if summary else 0.0,
        "rouge2": overlap_f1(summary, ref, 2) if summary else 0.0,
        "rougeL": rouge_l_score(summary, ref) if summary else 0.0,
        "charF6": 100.0 * char_fbeta(summary, ref) if summary else 0.0,  # chrF, beta=2, char 1-6 grams, 0-100
        "summary_words": len(summary.split()),
        "structured_evidence_metrics": linked["metrics"],
        "negation_conflicts": linked["diagnostics"].get("negation_conflict_count", 0),
    }
    if verification is not None:
        rec["nli"] = verification["metrics"]
        rec["nli_claims"] = verification["results"]
    if extra:
        rec.update(extra)
    return rec


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(statistics.mean(xs)) if xs else None


def aggregate(records):
    if not records:
        return {"n": 0}
    ev = [r.get("structured_evidence_metrics") or {} for r in records]
    nli = [r.get("nli") or {} for r in records]
    agg = {
        "n": len(records),
        "rouge1": _mean(r["rouge1"] for r in records),
        "rouge2": _mean(r["rouge2"] for r in records),
        "rougeL": _mean(r["rougeL"] for r in records),
        "charF6": _mean(r["charF6"] for r in records),
        "raw_json_valid": _mean(float(r["raw_json_valid"]) for r in records),
        "summary_valid": _mean(float(r["summary_valid"]) for r in records),
        "structural_valid": _mean(float(r["structural_valid"]) for r in records),
        "language_quality_valid": _mean(float(r["language_quality_valid"]) for r in records),
        "truncation_rate": _mean(float(r["hit_completion_cap"]) for r in records),
        "summary_words": _mean(r["summary_words"] for r in records),
        "evidence_support_proxy": _mean(x.get("evidence_support_proxy") for x in ev),
        "evidence_coverage": _mean(x.get("claim_evidence_coverage") for x in ev),
        "numeric_fidelity": _mean(x.get("numeric_fidelity_rate") for x in ev),
        "nli_support_rate": _mean(x.get("nli_support_rate") for x in nli),
        "nli_contradiction_rate": _mean(x.get("nli_contradiction_rate") for x in nli),
        "nli_faithfulness": _mean(x.get("nli_faithfulness") for x in nli),
        "summac_zs": _mean(x.get("summac_zs") for x in nli),
        "claims_per_summary": _mean(x.get("claim_count") for x in nli),
    }
    for key in ("bertscore_p", "bertscore_r", "bertscore_f1", "bertscore_f1_l24"):
        if all(key in r for r in records):
            agg[key] = _mean(r[key] for r in records)
    agg["selection_score"] = selection_score(agg)
    return agg


def selection_score(agg):
    """V3.9.4 `_quick_stage_score` weights, with the retrieval-proxy evidence term replaced by the
    mDeBERTa NLI support rate (V3.9.5 validation step). Used only on the validation split."""
    if not agg or not agg.get("n"):
        return float("-inf")
    weights = {"rougeL": 0.30, "rouge1": 0.15, "charF6": 0.05, "raw_json_valid": 0.15, "summary_valid": 0.10,
               "language_quality_valid": 0.05, "nli_support_rate": 0.10, "evidence_coverage": 0.08}
    values = dict(agg)
    values["charF6"] = (agg.get("charF6") or 0.0) / 100.0
    if agg.get("numeric_fidelity") is not None:
        weights["numeric_fidelity"] = 0.02
    score = sum(w * float(values.get(k) or 0.0) for k, w in weights.items()) / sum(weights.values())
    return float(score - 0.05 * float(agg.get("truncation_rate") or 0.0))


# ------------------------------------------------------------------ BERTScore (reported, never used for selection)
def add_bertscore(records, device="cuda", batch_size=16):
    """xlm-roberta-large BERTScore at layer 17 (primary) and layer 24 (V3.9.4 setting)."""
    from bert_score import score as bert_score
    preds = [r["summary"] or "-" for r in records]
    refs = [r["reference_summary"] for r in records]
    for layers, suffix in ((C.BERTSCORE_LAYERS, ""), (C.BERTSCORE_LAYERS_V394, "_l24")):
        P, R, F = bert_score(preds, refs, model_type=C.BERTSCORE_MODEL, num_layers=layers,
                             batch_size=batch_size, device=device, rescale_with_baseline=False, verbose=False)
        for r, p, rr, f in zip(records, P.tolist(), R.tolist(), F.tolist()):
            r["bertscore_p" + suffix], r["bertscore_r" + suffix], r["bertscore_f1" + suffix] = p, rr, f
    return records


# ------------------------------------------------------------------ paired statistics
METRICS_FOR_TESTS = ("rouge1", "rouge2", "rougeL", "charF6", "bertscore_f1", "nli_support_rate",
                     "nli_faithfulness", "summary_valid")


def metric_value(rec, key):
    if key in ("nli_support_rate", "nli_faithfulness", "nli_contradiction_rate"):
        return float((rec.get("nli") or {}).get(key, 0.0))
    v = rec.get(key)
    return float(v) if v is not None else None


def paired_test(a_records, b_records, key, n_boot=C.BOOTSTRAP_REPLICATES, n_perm=C.PERMUTATION_REPLICATES, seed=0):
    """Mean difference b - a over articles present in both, with a percentile bootstrap CI and a
    two-sided sign-flip permutation p-value."""
    a = {r["id"]: metric_value(r, key) for r in a_records}
    b = {r["id"]: metric_value(r, key) for r in b_records}
    ids = [i for i in a if i in b and a[i] is not None and b[i] is not None]
    d = [b[i] - a[i] for i in ids]
    n = len(d)
    if n == 0:
        return {"metric": key, "n_paired": 0}
    rng = random.Random(seed)
    mean = sum(d) / n
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo, hi = boots[int(0.025 * n_boot)], boots[min(n_boot - 1, int(0.975 * n_boot))]
    extreme = 0
    for _ in range(n_perm):
        s = sum(x if rng.random() < 0.5 else -x for x in d) / n
        if abs(s) >= abs(mean) - 1e-12:
            extreme += 1
    return {"metric": key, "n_paired": n, "mean_a": sum(a[i] for i in ids) / n, "mean_b": sum(b[i] for i in ids) / n,
            "diff": mean, "ci95": [lo, hi], "p_perm": (extreme + 1) / (n_perm + 1)}


def benjamini_hochberg(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    q = [0.0] * m
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, 1))):
        prev = min(prev, pvals[i] * m / rank)
        q[i] = prev
    return q


def compare_stages(base_records, other_records, label, metrics=METRICS_FOR_TESTS):
    rows = [paired_test(base_records, other_records, k) for k in metrics
            if all(metric_value(r, k) is not None for r in base_records[:1] + other_records[:1])]
    rows = [r for r in rows if r.get("n_paired")]
    qs = benjamini_hochberg([r["p_perm"] for r in rows]) if rows else []
    for r, q in zip(rows, qs):
        r["q_bh"] = q
        r["comparison"] = label
    return rows


def fmt(x, nd=4):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:.{nd}f}"
