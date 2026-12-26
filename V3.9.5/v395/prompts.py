"""CAG + RAG prompt construction (change 1).

Layout of every prompt (rendered with the Qwen3 chat template, thinking disabled):

    <system>  SYSTEM  (identical for every task)
    <user>    title + preloaded article block [CAG]   <- identical for every task on one article
              retrieved evidence block [RAG]           <- task specific
              current summary / verifier feedback      <- refinement only
              TASK instruction

* CAG (cache-augmented generation, Chan et al., WWW 2025): the article is preloaded as one fixed
  prefix. vLLM automatic prefix caching keeps its KV cache, so drafting, critique and every
  refinement round for the same article reuse it instead of re-encoding the article.
* RAG: a retriever adds the sentences the task needs. For drafting it brings salient sentences
  from the part of the article that does not fit in the CAG budget; for refinement it brings the
  evidence retrieved for each flagged claim (V3.9.4 hybrid BM25 + IDF + character retriever).
  This follows the hybrid CAG-RAG design (preloaded context plus selective retrieval).
"""
from __future__ import annotations

import json
from collections import Counter

from . import config as C
from .v394_helpers import lexical_tokens, normalize_text, select_context, sentence_score

# Instructions are written in compact English (Qwen3 follows English instructions reliably, and a
# Bangla instruction block cost about 830 Qwen3 tokens per prompt versus about 200 here). The
# article, the evidence and every summary stay in Bangla, and the model is told to answer in Bangla.
SYSTEM = (
    "You are a precise Bangla news summarization assistant. The news article in the user message is the "
    "only source of facts. Follow the TASK at the end of the user message and reply with one valid JSON "
    "object only: no Markdown, no explanation, no reasoning. Write natural, standard Bangla and do not copy "
    "English sentence structure. Never add facts, causes, motives, opinions or guesses that are not in the "
    "article. Keep numbers, dates, names and quotations exactly as in the article."
)

TASK_DRAFT = (
    "TASK: Write a short, informative summary of the article in 1-2 complete Bangla sentences. Keep the "
    "key people, organisations, places, events and numbers; leave out minor details. "
    'Return only {"summary":"..."}'
)

TASK_CRITIQUE = (
    "TASK: Check the current summary against the article. Briefly list, in Bangla, any factual errors, "
    "statements that are not in the article, missing key facts and language problems. If there are no "
    'problems, return an empty list. Return only {"issues":["..."]}'
)

TASK_REVISE_CONVENTIONAL = (
    "TASK: Improve the current summary using the review. Keep only facts stated in the article and add no "
    "guesses. Use 1-2 complete Bangla sentences. If the review lists no problems, return the summary "
    'unchanged. Return only {"summary":"..."}'
)

TASK_REVISE_EVIDENCE = (
    "TASK: Revise the summary using the verification results. Keep the facts of claims marked SUPPORTED. "
    "Correct claims marked CONTRADICTED using the evidence. For claims marked NOT ENOUGH EVIDENCE, say no "
    "more than the evidence states, or drop the claim. Evidence sentences may be combined. Do not add new "
    'events, numbers, causes or guesses. Use 1-2 complete Bangla sentences. Return only {"summary":"..."}'
)

VERDICT_LABEL = {"supported": "SUPPORTED", "contradicted": "CONTRADICTED", "insufficient": "NOT ENOUGH EVIDENCE"}

# Section headers; also used by the V3.9.5 prompt-leakage check.
H_TITLE = "Title: "
H_CAG = "Article [CAG, preloaded context]:"
H_CAG_CUT = "[The rest of the article is not shown here; the sentences needed are quoted in the RAG block below.]"
H_RAG_DRAFT = "Retrieved sentences [RAG]:"
H_RAG_CLAIM = "Claim-specific evidence [RAG]:"
H_RAG_ONLY = "Selected article sentences [RAG]:"
H_CURRENT = "Current summary:"
H_REVIEW = "Review:"
H_VERIFY = "Verification results (mDeBERTa NLI):"
H_NONE = "(none)"
LEAKAGE_PATTERN = (r"(?i)(?:\[CAG|\[RAG|\bTASK\s*:|\bTitle\s*:|Article \[|Current summary|Verification results|"
                   r"Retrieved sentences|Claim-specific evidence|Selected article sentences|NOT ENOUGH EVIDENCE|"
                   r"\bSUPPORTED\b|\bCONTRADICTED\b|entailment=|\[S\d{3}\])")


def sentence_block(rows):
    return "\n".join(f"[{r['sentence_id']}] {r['text']}" for r in rows)


class PromptBuilder:
    """Builds token-budgeted prompts with a fixed per-article CAG prefix."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self._len_cache = {}

    # ---------------------------------------------------------------- token helpers
    def n_tokens(self, text):
        key = str(text)
        if key not in self._len_cache:
            self._len_cache[key] = len(self.tok(key, add_special_tokens=False)["input_ids"])
        return self._len_cache[key]

    def render(self, user_text):
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text}]
        try:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _fit(self, rows, budget):
        kept, used = [], 0
        for r in rows:
            n = self.n_tokens(f"[{r['sentence_id']}] {r['text']}\n")
            if used + n > budget:
                break
            kept.append(r)
            used += n
        return kept

    # ---------------------------------------------------------------- context selection
    def cag_rows(self, source_rows, budget=None):
        """Contiguous article prefix that fits the CAG budget (the preloaded knowledge)."""
        budget = C.CAG_ARTICLE_TOKENS if budget is None else budget
        rows = self._fit(source_rows, budget)
        if not rows and source_rows:  # a single very long lead sentence: keep a token-truncated copy
            first = dict(source_rows[0])
            ids = self.tok(first["text"], add_special_tokens=False)["input_ids"][: max(32, budget - 16)]
            first["text"] = self.tok.decode(ids).rstrip() + "…"
            rows = [first]
        return rows

    def rag_draft_rows(self, title, source_rows, cag_ids, budget=None, k=C.RAG_TOP_K):
        """Salient sentences outside the CAG block (V17.5 salience scorer), in article order."""
        budget = C.RAG_TOKENS if budget is None else budget
        title_terms = set(lexical_tokens(title))
        freq = Counter(t for r in source_rows for t in lexical_tokens(r["text"]))
        pool = [(i, r) for i, r in enumerate(source_rows) if r["sentence_id"] not in cag_ids]
        if not pool:  # whole article already preloaded: emphasise the most salient non-lead sentences
            pool = [(i, r) for i, r in enumerate(source_rows) if i >= 3] or list(enumerate(source_rows))
        ranked = sorted(pool, key=lambda x: sentence_score(x[1]["text"], title_terms, freq, x[0], len(source_rows)),
                        reverse=True)
        chosen, used = [], 0
        for i, r in ranked:
            n = self.n_tokens(f"[{r['sentence_id']}] {r['text']}\n")
            if used + n > budget:
                continue
            chosen.append((i, r))
            used += n
            if len(chosen) >= k:
                break
        return [r for _, r in sorted(chosen, key=lambda x: x[0])]

    # ---------------------------------------------------------------- prompt pieces
    @staticmethod
    def cag_prefix(title, cag_rows, truncated):
        text = H_TITLE + normalize_text(title) + "\n" + H_CAG + "\n" + sentence_block(cag_rows)
        if truncated:
            text += "\n" + H_CAG_CUT
        return text

    def draft_user(self, prefix, rag_rows):
        rag = sentence_block(rag_rows) if rag_rows else H_NONE
        return f"{prefix}\n\n{H_RAG_DRAFT}\n{rag}\n\n{TASK_DRAFT}"

    def critique_user(self, prefix, summary):
        return f"{prefix}\n\n{H_CURRENT}\n{summary}\n\n{TASK_CRITIQUE}"

    def revise_conventional_user(self, prefix, summary, issues):
        issues_text = json.dumps({"issues": list(issues)[:6]}, ensure_ascii=False)
        return f"{prefix}\n\n{H_CURRENT}\n{summary}\n\n{H_REVIEW}\n{issues_text}\n\n{TASK_REVISE_CONVENTIONAL}"

    def revise_evidence_user(self, prefix, summary, evidence_rows, claim_feedback):
        lines = []
        for c in claim_feedback:
            ev = ", ".join(c.get("evidence_ids", [])[:4]) or "-"
            lines.append(f"- {c['claim_id']} [{VERDICT_LABEL.get(c['verdict'], c['verdict'])}; "
                         f"entailment={c['entail']:.2f}, contradiction={c['contra']:.2f}; evidence: {ev}] "
                         f"{c['claim']}")
        return (f"{prefix}\n\n{H_RAG_CLAIM}\n{sentence_block(evidence_rows) or H_NONE}\n\n"
                f"{H_CURRENT}\n{summary}\n\n{H_VERIFY}\n" + "\n".join(lines) +
                f"\n\n{TASK_REVISE_EVIDENCE}")

    # ---------------------------------------------------------------- full draft prompts (+ ablations)
    def build_draft(self, title, source_rows, mode="cag_rag", max_prompt_tokens=None):
        """mode: cag_rag (V3.9.5 default) | cag_only | rag_only (V3.9.4-style selected context).

        The ablations get the same total article budget (CAG + RAG tokens) so only the context
        strategy differs. Budgets are shrunk and the prompt rebuilt until the rendered prompt fits."""
        limit = C.MAX_PROMPT_TOKENS if max_prompt_tokens is None else max_prompt_tokens
        cag_budget, rag_budget = C.CAG_ARTICLE_TOKENS, C.RAG_TOKENS
        for _ in range(12):
            built = self._build_draft_once(title, source_rows, mode, cag_budget, rag_budget)
            over = built["prompt_tokens"] - limit
            if over <= 0:
                return built
            cag_budget = max(64, cag_budget - over - 24)
            if cag_budget == 64:
                rag_budget = max(0, rag_budget - over - 24)
        raise RuntimeError(f"cannot fit prompt under {limit} tokens")

    def _build_draft_once(self, title, source_rows, mode, cag_budget, rag_budget):
        total = cag_budget + rag_budget
        if mode == "cag_rag":
            cag = self.cag_rows(source_rows, budget=cag_budget)
            cag_ids = {r["sentence_id"] for r in cag}
            truncated = len(cag) < len(source_rows)
            rag = self.rag_draft_rows(title, source_rows, cag_ids, budget=rag_budget)
            prefix = self.cag_prefix(title, cag, truncated)
            user = self.draft_user(prefix, rag)
        elif mode == "cag_only":
            cag = self.cag_rows(source_rows, budget=total)
            truncated = len(cag) < len(source_rows)
            rag = []
            prefix = self.cag_prefix(title, cag, truncated)
            user = f"{prefix}\n\n{TASK_DRAFT}"
        elif mode == "rag_only":
            # V3.9.4 / V17.5 context: lead-3 plus the most salient sentences (12 in total); if that is
            # over budget, drop the lowest-scoring non-lead sentence until it fits.
            article = " ".join(r["text"] for r in source_rows)
            selected, _ = select_context(title, article)
            title_terms = set(lexical_tokens(title))
            freq = Counter(t for r in source_rows for t in lexical_tokens(r["text"]))
            order = {r["sentence_id"]: i for i, r in enumerate(source_rows)}

            def _score(r):
                return sentence_score(r["text"], title_terms, freq, order.get(r["sentence_id"], 0), len(source_rows))

            while len(selected) > 1 and sum(self.n_tokens(f"[{r['sentence_id']}] {r['text']}\n") for r in selected) > total:
                droppable = [r for r in selected if order.get(r["sentence_id"], 0) >= 3] or selected[1:]
                selected.remove(min(droppable, key=_score))
            cag, truncated = [], True
            rag = selected
            user = (H_TITLE + normalize_text(title) + "\n" + H_RAG_ONLY + "\n"
                    + sentence_block(selected) + "\n\n" + TASK_DRAFT)
            prefix = None
        else:
            raise ValueError(mode)
        prompt = self.render(user)
        return {
            "prompt": prompt,
            "prompt_tokens": self.n_tokens(prompt),
            "cag_ids": [r["sentence_id"] for r in cag],
            "cag_truncated": bool(truncated),
            "rag_ids": [r["sentence_id"] for r in rag],
            "cag_prefix_text": prefix,
            "context_mode": mode,
        }

    def prefix_for(self, row):
        """Rebuild the exact CAG prefix text of a prepared row (identical across tasks)."""
        by_id = {r["sentence_id"]: r for r in row["source_rows"]}
        cag = [by_id[i] for i in row["cag_ids"] if i in by_id]
        return self.cag_prefix(row["title"], cag, row["cag_truncated"])
