"""Claim-level NLI verification with mDeBERTa (change 6: replaces the Qwen3-8B self-verifier).

For every atomic claim of a summary (V3.9.4 Bangla claim splitter):
  1. RAG premise  - evidence retrieved by the V3.9.4 hybrid BM25 + IDF + character retriever
                    (top-4 sentences plus neighbours), joined in article order;
  2. CAG premises - overlapping windows of consecutive article sentences covering the whole
                    article (SummaC zero-shot style), so a retriever miss cannot hide support.
The NLI model scores (premise, claim) pairs. Verdicts:
  supported     max entailment over all premises >= 0.5
  contradicted  not supported and (contradiction on the RAG premise >= 0.5, or a V3.9.4
                deterministic numeric / negation conflict)
  insufficient  otherwise
The verifier is a separate model from the generator, unlike the V3.9.4 Qwen3 self-verifier.
It is still an automatic proxy, not a human factuality judgement.
"""
from __future__ import annotations

import statistics
from collections import OrderedDict

from . import config as C
from .v394_helpers import _retrieve_claim_evidence, extract_atomic_claims, normalize_text


def article_windows(source_rows, size=C.NLI_WINDOW_SENTENCES, stride=2):
    rows = [r for r in source_rows if r.get("text")]
    if not rows:
        return []
    if len(rows) <= size:
        return [rows]
    starts = list(range(0, len(rows) - size + 1, stride))
    if starts[-1] != len(rows) - size:
        starts.append(len(rows) - size)
    return [rows[s:s + size] for s in starts]


class NLIVerifier:
    def __init__(self, model_name=C.NLI_MODEL, device="cuda", batch_size=C.NLI_BATCH, cache_size=200_000):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.tok = AutoTokenizer.from_pretrained(model_name)
        # mDeBERTa-v3 is not stable in fp16 (model card), so it runs in fp32.
        try:  # transformers 5 renamed torch_dtype -> dtype
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=torch.float32)
        except TypeError:
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name, torch_dtype=torch.float32)
        self.model.to(device).eval()
        labels = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        self.i_ent = next(i for i, v in labels.items() if v.startswith("entail"))
        self.i_con = next(i for i, v in labels.items() if v.startswith("contra"))
        self.i_neu = next(i for i, v in labels.items() if v.startswith("neutral"))
        self.cache = OrderedDict()
        self.cache_size = cache_size
        self.pairs_scored = 0

    def _forward(self, batch):
        enc = self.tok([p for p, _ in batch], [h for _, h in batch], return_tensors="pt", padding=True,
                       truncation="only_first", max_length=C.NLI_MAX_LENGTH).to(self.device)
        with self.torch.inference_mode():
            return self.model(**enc).logits.float().softmax(-1).cpu().tolist()

    def probs(self, pairs):
        """pairs: list of (premise, hypothesis) -> list of (entail, neutral, contra)."""
        out = [None] * len(pairs)
        todo = []
        for i, pair in enumerate(pairs):
            hit = self.cache.get(pair)
            if hit is not None:
                out[i] = hit
                self.cache.move_to_end(pair)
            else:
                todo.append(i)
        todo.sort(key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))  # similar lengths together: less padding
        start = 0
        while start < len(todo):
            idx = todo[start:start + self.batch_size]
            try:
                probs = self._forward([pairs[i] for i in idx])
            except self.torch.OutOfMemoryError:
                if self.batch_size == 1:
                    raise
                probs = None
            if probs is None:  # retry outside the except block so the failed tensors are released
                self.torch.cuda.empty_cache()
                self.batch_size = max(1, self.batch_size // 2)
                print(f"NLI: out of memory, batch size reduced to {self.batch_size}", flush=True)
                continue
            for i, row in zip(idx, probs):
                val = (row[self.i_ent], row[self.i_neu], row[self.i_con])
                out[i] = val
                self.cache[pairs[i]] = val
            self.pairs_scored += len(idx)
            start += len(idx)
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return out

    def verify(self, summary, source_rows):
        summary = normalize_text(summary)
        claims = extract_atomic_claims(summary) if summary else []
        windows = article_windows(source_rows)
        order = {r["sentence_id"]: i for i, r in enumerate(source_rows)}
        plan, pairs = [], []
        for c in claims:
            evidence, meta = _retrieve_claim_evidence(c["claim"], source_rows)
            evidence = sorted(evidence, key=lambda x: order.get(x["sentence_id"], 0))
            rag_premise = " ".join(x["text"] for x in evidence)
            premises = ([rag_premise] if rag_premise else []) + [" ".join(r["text"] for r in w) for w in windows]
            plan.append((c, evidence, meta, bool(rag_premise), len(pairs), len(premises)))
            pairs.extend((p, c["claim"]) for p in premises)
        scores = self.probs(pairs) if pairs else []
        results = []
        for c, evidence, meta, has_rag, start, n in plan:
            sc = scores[start:start + n]
            best = max(range(n), key=lambda j: sc[j][0]) if n else None
            entail = sc[best][0] if n else 0.0
            rag_contra = sc[0][2] if (n and has_rag) else 0.0
            zs = max((s[0] - s[2]) for s in sc) if n else -1.0
            deterministic_conflict = bool(meta.get("numeric_conflict")) or not bool(meta.get("negation_ok", True))
            if entail >= C.NLI_ENTAIL_THRESHOLD and not deterministic_conflict:
                verdict, source = "supported", "nli"
            elif rag_contra >= C.NLI_CONTRA_THRESHOLD:
                verdict, source = "contradicted", "nli"
            elif deterministic_conflict:
                verdict, source = "contradicted", "deterministic_guard"
            else:
                verdict, source = "insufficient", "nli"
            evidence_ids = [x["sentence_id"] for x in evidence]
            if best is not None and (best > 0 or not has_rag):
                w = windows[best - 1 if has_rag else best]
                evidence_ids += [r["sentence_id"] for r in w if r["sentence_id"] not in evidence_ids]
            results.append({
                "claim_id": c["claim_id"], "claim": c["claim"], "verdict": verdict, "verdict_source": source,
                "entail": round(entail, 4), "contra": round(rag_contra, 4), "summac_zs": round(zs, 4),
                "best_premise": "rag" if (best == 0 and has_rag) else "window",
                "evidence_ids": evidence_ids[:8],
                "numeric_conflict": bool(meta.get("numeric_conflict")),
                "negation_ok": bool(meta.get("negation_ok", True)),
                "retrieval_best_score": round(float(meta.get("best_score", 0.0)), 4),
            })
        n = len(results)
        metrics = {
            "claim_count": n,
            "nli_supported": sum(r["verdict"] == "supported" for r in results),
            "nli_contradicted": sum(r["verdict"] == "contradicted" for r in results),
            "nli_insufficient": sum(r["verdict"] == "insufficient" for r in results),
            "nli_support_rate": (sum(r["verdict"] == "supported" for r in results) / n) if n else 0.0,
            "nli_contradiction_rate": (sum(r["verdict"] == "contradicted" for r in results) / n) if n else 0.0,
            "nli_faithfulness": statistics.mean(r["entail"] for r in results) if n else 0.0,
            "summac_zs": statistics.mean(r["summac_zs"] for r in results) if n else -1.0,
        }
        return {"results": results, "metrics": metrics, "nli_model": self.model_name}


def issue_counts(verification):
    res = (verification or {}).get("results", [])
    return {
        "supported": sum(r["verdict"] == "supported" for r in res),
        "issues": sum(r["verdict"] in ("contradicted", "insufficient") for r in res),
        "contradicted": sum(r["verdict"] == "contradicted" for r in res),
        "claims": len(res),
    }
