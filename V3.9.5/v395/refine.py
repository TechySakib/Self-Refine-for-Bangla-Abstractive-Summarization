"""CAG + RAG self-refinement with mDeBERTa verification (changes 1, 4, 6).

For each micro-batch of articles (kept small so their CAG prefixes stay in vLLM's KV cache):
  draft  : greedy summary from the selected model (same prompt as training/evaluation)
  verify : mDeBERTa NLI claim verification (RAG premise + full-article windows)
  SR0    : conventional Self-Refine - critique then revise, article prefix only
  SR1    : evidence-guided - revise with claim-specific RAG evidence and the NLI verdicts
  gate   : the same NLI acceptance gate for SR0 and SR1 (a revision is kept only if it reduces
           NLI-flagged claims without losing supported claims or adding contradictions)
Every prompt for one article starts with the identical system + CAG prefix, so vLLM's automatic
prefix cache reuses the article's KV cache across all calls (cache statistics are reported).
Ungated round-1 revisions are also scored to show what the gate changes.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import config as C
from .metrics import language_quality, score_output
from .nli import issue_counts
from .prompts import PromptBuilder
from .v394_helpers import (_token_f1, extract_atomic_claims, normalize_text, parse_json_object,
                           parse_summary_output_recover, summary_complete)


def parse_summary(raw):
    return normalize_text(parse_summary_output_recover(raw).get("summary", ""))


def is_valid(summary):
    return bool(summary) and summary_complete(summary) and language_quality(summary)["valid"]


def gate(current, candidate, ver_before, ver_after):
    candidate = normalize_text(candidate)
    if not candidate:
        return False, "empty_candidate"
    if candidate == normalize_text(current):
        return False, "unchanged_candidate"
    if not summary_complete(candidate):
        return False, "candidate_structurally_invalid"
    q = language_quality(candidate)
    if not q["valid"]:
        return False, "candidate_language_integrity_failed:" + ",".join(q["reasons"])
    if not is_valid(current):
        return True, "repaired_invalid_draft"
    before, after = issue_counts(ver_before), issue_counts(ver_after)
    supported_before = [r["claim"] for r in ver_before["results"] if r["verdict"] == "supported"]
    cand_claims = [c["claim"] for c in extract_atomic_claims(candidate)]
    if not all(any(_token_f1(s, c) >= C.SUPPORTED_CLAIM_PRESERVE_F1 for c in cand_claims) for s in supported_before):
        return False, "dropped_or_changed_a_supported_claim"
    if after["contradicted"] > before["contradicted"]:
        return False, "introduced_contradiction"
    if after["issues"] < before["issues"] and after["supported"] >= before["supported"]:
        return True, "reduced_nli_flagged_claims"
    return False, "no_nli_verified_improvement"


def needs_revision(summary, ver):
    return (not is_valid(summary)) or any(r["verdict"] != "supported" for r in ver["results"]) or not ver["results"]


def evidence_rows_for(row, ver, builder):
    by_id = {r["sentence_id"]: r for r in row["source_rows"]}
    order = {r["sentence_id"]: i for i, r in enumerate(row["source_rows"])}
    wanted = []
    for res in ver["results"]:
        if res["verdict"] != "supported":
            wanted += [i for i in res["evidence_ids"] if i not in wanted]
    chosen, used = [], 0
    for sid in wanted:
        r = by_id.get(sid)
        if not r:
            continue
        n = builder.n_tokens(f"[{sid}] {r['text']}\n")
        if used + n > C.REFINE_EVIDENCE_TOKENS:
            continue
        chosen.append(r)
        used += n
    return sorted(chosen, key=lambda r: order[r["sentence_id"]])


MAX_REFINE_PROMPT = C.VLLM_MAX_MODEL_LEN - 448  # room for the longest (retry) completion


def sr1_prompt(builder, row, st):
    """Evidence-guided revision prompt; evidence sentences are dropped until the prompt fits."""
    prefix = builder.prefix_for(row)
    evidence = evidence_rows_for(row, st["ver"], builder)
    feedback = claim_feedback(st["ver"])
    while True:
        prompt = builder.render(builder.revise_evidence_user(prefix, st["cur"], evidence, feedback))
        if builder.n_tokens(prompt) <= C.REFINE_MAX_PROMPT_TOKENS or not evidence:
            return prompt
        evidence = evidence[:-1]


def claim_feedback(ver):
    if not ver["results"]:
        return [{"claim_id": "C000", "claim": "(no verifiable claim; write a complete factual summary)",
                 "verdict": "insufficient", "entail": 0.0, "contra": 0.0, "evidence_ids": []}]
    return ver["results"]


def load_checkpoint(path):
    """id -> saved state of finished articles; a line cut off by a kill is ignored."""
    done = {}
    if path and Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[rec["id"]] = rec
    return done


def run(rows, gen, adapter, verifier, stage_prefix, methods=("sr0", "sr1"), rounds=C.MAX_REFINEMENT_ROUNDS,
        microbatch=C.REFINE_MICROBATCH, log=print, checkpoint=None, beat=lambda: None,
        refine_adapter="same", critique_tokens=256):
    """adapter writes the drafts; refine_adapter critiques and revises ("same" = the draft adapter,
    None = the original Qwen3-8B without any adapter)."""
    if refine_adapter == "same":
        refine_adapter = adapter
    builder = PromptBuilder(gen.llm.get_tokenizer())
    final = {m: {} for m in methods}
    ungated = {m: {} for m in methods}
    traces = {m: {} for m in methods}
    drafts, draft_raw = {}, {}
    t0 = time.time()
    saved = load_checkpoint(checkpoint)
    for r in rows:
        s = saved.get(r["id"])
        if s:
            draft_raw[r["id"]], drafts[r["id"]] = s["draft_raw"], s["draft"]
            for m in methods:
                final[m][r["id"]], ungated[m][r["id"]] = s["final"][m], s["ungated"][m]
                if s["traces"][m]:
                    traces[m][r["id"]] = s["traces"][m]
    pending = [r for r in rows if r["id"] not in saved]
    if len(pending) < len(rows):
        log(f"refine {stage_prefix}: resuming, {len(rows) - len(pending)}/{len(rows)} articles already done", flush=True)
    for b in range(0, len(pending), microbatch):
        batch = pending[b:b + microbatch]
        beat()
        outs = gen.greedy([r["prompt"] for r in batch], adapter=adapter)
        for r, o in zip(batch, outs):
            draft_raw[r["id"]] = o
            drafts[r["id"]] = parse_summary(o["raw_output"])
        beat()
        ver0 = {r["id"]: verifier.verify(drafts[r["id"]], r["source_rows"]) for r in batch}
        for m in methods:
            state = {r["id"]: {"cur": drafts[r["id"]], "ver": ver0[r["id"]], "active": True} for r in batch}
            for rnd in range(1, rounds + 1):
                beat()
                active = [r for r in batch if state[r["id"]]["active"]]
                if m == "sr1":
                    todo = [r for r in active if needs_revision(state[r["id"]]["cur"], state[r["id"]]["ver"])]
                    for r in active:
                        if r not in todo:
                            state[r["id"]]["active"] = False
                            traces[m].setdefault(r["id"], []).append({"round": rnd, "status": "no_revision_needed"})
                    prompts = [sr1_prompt(builder, r, state[r["id"]]) for r in todo]
                    critiques = [None] * len(todo)
                else:
                    todo = list(active)
                    crit_prompts = [builder.render(builder.critique_user(builder.prefix_for(r), state[r["id"]]["cur"]))
                                    for r in todo]
                    crit_out = gen.greedy(crit_prompts, adapter=refine_adapter, max_tokens=critique_tokens, retry_tokens=0) if todo else []
                    critiques = []
                    keep = []
                    for r, o in zip(todo, crit_out):
                        parsed = parse_json_object(o["raw_output"])
                        obj = parsed or {}
                        issues = [str(x) for x in (obj.get("issues") or []) if str(x).strip()][:6]
                        critiques.append(issues)
                        if issues:
                            keep.append(r)
                        else:
                            state[r["id"]]["active"] = False
                            traces[m].setdefault(r["id"], []).append({"round": rnd, "status": ("critique_found_no_issue" if "issues" in obj
                                                                                 else "critique_unusable"),
                                                                      "critique_raw": o["raw_output"][:400]})
                    critiques = [c for c in critiques if c]
                    todo = keep
                    prompts = [builder.render(builder.revise_conventional_user(builder.prefix_for(r),
                                                                                state[r["id"]]["cur"], iss))
                               for r, iss in zip(todo, critiques)]
                fits = [builder.n_tokens(p) <= MAX_REFINE_PROMPT for p in prompts]
                for r, ok_len in zip(todo, fits):
                    if not ok_len:
                        state[r["id"]]["active"] = False
                        traces[m].setdefault(r["id"], []).append({"round": rnd, "status": "skipped_prompt_over_budget"})
                todo = [r for r, ok_len in zip(todo, fits) if ok_len]
                critiques = [c for c, ok_len in zip(critiques, fits) if ok_len]
                prompts = [p for p, ok_len in zip(prompts, fits) if ok_len]
                if not todo:
                    break
                beat()
                rev = gen.greedy(prompts, adapter=refine_adapter)
                beat()
                for i, (r, o) in enumerate(zip(todo, rev)):
                    st = state[r["id"]]
                    cand = parse_summary(o["raw_output"])
                    ver_c = verifier.verify(cand, r["source_rows"]) if cand else {"results": [], "metrics": {}}
                    ok, reason = gate(st["cur"], cand, st["ver"], ver_c)
                    if rnd == 1:
                        ungated[m][r["id"]] = cand if (cand and summary_complete(cand)) else st["cur"]
                    traces[m].setdefault(r["id"], []).append({
                        "round": rnd, "status": "accepted" if ok else "rejected", "reason": reason,
                        "candidate": cand, "critique": critiques[i] if m == "sr0" else None,
                        "prompt_tokens": o["prompt_tokens"],
                        "issues_before": issue_counts(st["ver"]), "issues_after": issue_counts(ver_c)})
                    if ok:
                        st["cur"], st["ver"] = cand, ver_c
                    else:
                        st["active"] = False
            for r in batch:
                final[m][r["id"]] = state[r["id"]]["cur"]
                ungated[m].setdefault(r["id"], drafts[r["id"]])
        if checkpoint:
            with open(checkpoint, "a", encoding="utf-8") as fh:
                for r in batch:
                    i = r["id"]
                    fh.write("\n" + json.dumps({"id": i, "draft_raw": draft_raw[i], "draft": drafts[i],
                                                "final": {m: final[m][i] for m in methods},
                                                "ungated": {m: ungated[m][i] for m in methods},
                                                "traces": {m: traces[m].get(i, []) for m in methods}},
                                               ensure_ascii=False))
        log(f"refine {stage_prefix}: {len(drafts)}/{len(rows)} articles, "
            f"{time.time() - t0:.0f}s", flush=True)

    def as_raw(summary):
        return json.dumps({"summary": summary}, ensure_ascii=False)

    def score_row(r, *args, **kw):
        beat()
        return score_output(r, *args, **kw)

    records = {f"{stage_prefix}_draft": [score_row(r, draft_raw[r["id"]]["raw_output"], verifier, f"{stage_prefix}_draft",
                                                      hit_cap=draft_raw[r["id"]]["finish_reason"] == "length",
                                                      prompt_tokens=draft_raw[r["id"]]["prompt_tokens"],
                                                      completion_tokens=draft_raw[r["id"]]["completion_tokens"])
                                         for r in rows]}
    draft_json_valid = {x["id"]: x["raw_json_valid"] for x in records[f"{stage_prefix}_draft"]}
    for m in methods:
        for kind, store in (("", final[m]), ("_ungated", ungated[m])):
            stage = f"{stage_prefix}_{m}{kind}"
            recs = []
            for r in rows:
                rec = score_row(r, as_raw(store[r["id"]]), verifier, stage)
                rec["raw_json_valid"] = draft_json_valid[r["id"]]  # JSON validity belongs to the draft output
                rec["refinement_changed"] = store[r["id"]] != drafts[r["id"]]
                if not kind:
                    rec["refinement_trace"] = traces[m].get(r["id"], [])
                recs.append(rec)
            records[stage] = recs
    return records
