"""Reinforcement learning to increase BERTScore for Bangla abstractive summarization (XL-Sum Bangla).

Policy:  csebuetnlp/mT5_multilingual_XLSum (mT5-base, already fine-tuned on XL-Sum; the starting point).
Reward:  BERTScore F1 against the reference summary, scored exactly like scripts/calculate_bertscore.py
         (xlm-roberta-base, default layer, no idf, no baseline rescaling), minus penalties for summaries
         longer than the 28-word cap, very short summaries, and repeated trigrams.
Method:  RLOO policy gradient (K samples per article; each sample's baseline is the mean reward of the
         other K-1 samples), plus a per-token KL penalty to the frozen starting model.
Eval:    before vs after RL with the same decoding (beam 4, no_repeat_ngram_size 2) on
           * main150  - the project's 150-article test sample (re-drawn with dataset.py's sampler, seed 43)
           * test     - the full XL-Sum Bangla test split
         BERTScore P/R/F1, ROUGE-1/2/L (Bangla-aware tokenizer from src/bangla_refine/metrics.py), word counts,
         paired bootstrap CI and Wilcoxon test on the F1 difference.

Runs as a Kaggle script kernel (GPU T4 x2, internet on): policy on GPU 0, reference model + scorer on GPU 1.
Settings can be overridden with RL_* environment variables (see CFG). RL_MODE=smoke runs a few steps only.
"""
import csv
import json
import os
import random
import re
import subprocess
import sys
import tarfile
import time
import unicodedata
import urllib.request

ON_KAGGLE = os.path.exists("/kaggle/working")
if ON_KAGGLE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rouge-score"], check=False)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "bert-score"], check=False)

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def env(name, default, cast=str):
    v = os.environ.get("RL_" + name.upper())
    return default if v is None else cast(v)


MODE = env("mode", "full")
SMOKE = MODE == "smoke"
CFG = {
    "mode": MODE,
    "policy": env("policy", "csebuetnlp/mT5_multilingual_XLSum"),
    "scorer": env("scorer", "xlm-roberta-base"),          # same as scripts/calculate_bertscore.py
    "out": env("out", "/kaggle/working/rl_out" if ON_KAGGLE else "rl_out"),
    "data": env("data", "/tmp/xlsum" if ON_KAGGLE else "data/raw"),
    "max_src_tokens": env("max_src_tokens", 512, int),
    "max_new_tokens": env("max_new_tokens", 84, int),     # model card value
    "k": env("k", 4, int),                                # samples per article
    "batch_articles": env("batch_articles", 4, int),
    "accum": env("accum", 2, int),                        # 8 articles / 32 samples per update
    "lr": env("lr", 1e-5, float),
    "kl_beta": env("kl_beta", 0.05, float),
    "temperature": env("temperature", 1.0, float),
    "word_cap": env("word_cap", 28, int),                 # summaries above 28 words are penalised
    "min_words": env("min_words", 8, int),
    "len_coef": env("len_coef", 0.5, float),
    "rep_coef": env("rep_coef", 0.5, float),
    "train_hours": env("train_hours", 0.15 if SMOKE else 8.5, float),
    "max_updates": env("max_updates", 6 if SMOKE else 100000, int),
    "eval_every": env("eval_every", 3 if SMOKE else 150, int),  # in optimizer updates
    "val_n": env("val_n", 16 if SMOKE else 200, int),
    "test_limit": env("test_limit", 16 if SMOKE else 0, int),   # 0 = full test split
    "eval_batch": env("eval_batch", 16, int),
    "beams": env("beams", 4, int),
    "seed": env("seed", 0, int),
    "tiny_policy": env("tiny_policy", 0, int),            # local CPU test: random tiny mT5
    "dummy_scorer": env("dummy_scorer", 0, int),          # local CPU test: char-overlap F1 instead of BERTScore
}
os.makedirs(CFG["out"], exist_ok=True)
T0 = time.time()


def log(*a):
    msg = f"[{(time.time() - T0) / 60:7.1f} min] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(os.path.join(CFG["out"], "progress.txt"), "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ------------------------------------------------------------------ data
XLSUM_URL = "https://huggingface.co/datasets/csebuetnlp/xlsum/resolve/main/data/bengali_XLSum_v2.0.tar.bz2"
ALIASES = {"bengali_train.jsonl": "train", "bengali_dev.jsonl": "val", "bengali_val.jsonl": "val",
           "bengali_validation.jsonl": "val", "bengali_test.jsonl": "test"}


def load_xlsum(data_dir):
    os.makedirs(data_dir, exist_ok=True)
    paths = {s: os.path.join(data_dir, f"bengali_{s}.jsonl") for s in ("train", "val", "test")}
    if not all(os.path.exists(p) for p in paths.values()):
        arc = os.path.join(data_dir, "bengali_XLSum_v2.0.tar.bz2")
        if not os.path.exists(arc):
            log("downloading XL-Sum Bangla")
            urllib.request.urlretrieve(XLSUM_URL, arc)
        with tarfile.open(arc, "r:bz2") as t:
            for m in t.getmembers():
                split = ALIASES.get(os.path.basename(m.name))
                if split and m.isfile() and not os.path.exists(paths[split]):
                    with t.extractfile(m) as src, open(paths[split], "wb") as dst:
                        dst.write(src.read())
    out = {}
    for s, p in paths.items():
        df = pd.read_json(p, lines=True, dtype={"id": str})
        # same basic checks as src/bangla_refine/dataset.py::prepare_samples
        df = df.dropna(subset=["id", "text", "summary"])
        for c in ("id", "text", "summary"):
            df[c] = df[c].astype(str)
        out[s] = df.drop_duplicates(subset=["id"]).reset_index(drop=True)
    return out


def stratified_length_sample(df, n, seed=42):
    """Copied from src/bangla_refine/dataset.py so main150 is the project's own test sample."""
    if n == len(df):
        return df.sample(frac=1, random_state=seed).reset_index(drop=True)
    work = df.copy()
    lengths = work["text"].fillna("").astype(str).str.len()
    q = min(4, n, max(1, lengths.nunique()))
    if q <= 1:
        return work.sample(n=n, random_state=seed).reset_index(drop=True)
    work["_length_bin"] = pd.qcut(lengths.rank(method="first"), q=q, labels=False, duplicates="drop")
    bins = sorted(work["_length_bin"].dropna().unique())
    base, remainder = divmod(n, len(bins))
    selected, selected_indices = [], set()
    for i, bin_id in enumerate(bins):
        group = work[work["_length_bin"] == bin_id]
        take = min(len(group), base + (1 if i < remainder else 0))
        part = group.sample(n=take, random_state=seed + i)
        selected.append(part); selected_indices.update(part.index.tolist())
    result = pd.concat(selected) if selected else work.iloc[0:0]
    if len(result) < n:
        remaining = work.loc[~work.index.isin(selected_indices)]
        result = pd.concat([result, remaining.sample(n=n - len(result), random_state=seed + 999)])
    return (result.drop(columns=["_length_bin"], errors="ignore")
            .sample(frac=1, random_state=seed).reset_index(drop=True))


def clean_ws(t):  # model card's WHITESPACE_HANDLER
    return re.sub(r"\s+", " ", re.sub(r"\n+", " ", t.strip()))


# ------------------------------------------------------------------ metrics
class BanglaWhitespaceTokenizer:  # from src/bangla_refine/metrics.py
    def tokenize(self, text):
        text = unicodedata.normalize("NFC", str(text or "")).lower()
        text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
        return text.split()


def n_words(t):
    return len(t.split())


def rep_fraction(t):
    w = t.split()
    tri = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    return 0.0 if not tri else 1.0 - len(set(tri)) / len(tri)


class Scorer:
    def __init__(self, device):
        if CFG["dummy_scorer"]:
            self.bs = None
            return
        from bert_score import BERTScorer
        self.bs = BERTScorer(model_type=CFG["scorer"], device=str(device), batch_size=64)

    def __call__(self, cands, refs):
        """-> (P, R, F1) numpy arrays. Empty candidates score 0."""
        cands = [c if c.strip() else "" for c in cands]
        if self.bs is None:
            out = []
            for c, r in zip(cands, refs):
                a, b = set(c), set(r)
                p = len(a & b) / max(len(a), 1); rr = len(a & b) / max(len(b), 1)
                out.append((p, rr, 2 * p * rr / max(p + rr, 1e-9)))
            return tuple(np.array(x) for x in zip(*out))
        idx = [i for i, c in enumerate(cands) if c]
        P, R, F1 = (np.zeros(len(cands)) for _ in range(3))
        if idx:
            with torch.no_grad():
                p, r, f = self.bs.score([cands[i] for i in idx], [refs[i] for i in idx])
            P[idx], R[idx], F1[idx] = p.numpy(), r.numpy(), f.numpy()
        return P, R, F1


def reward_fn(scorer, cands, refs):
    _, _, f1 = scorer(cands, refs)
    cap, mn = CFG["word_cap"], CFG["min_words"]
    w = np.array([n_words(c) for c in cands], dtype=float)
    pen_len = CFG["len_coef"] * (np.clip(w - cap, 0, None) / cap + np.clip(mn - w, 0, None) / mn)
    pen_rep = CFG["rep_coef"] * np.array([rep_fraction(c) for c in cands])
    return f1 - pen_len - pen_rep, f1, w


# ------------------------------------------------------------------ models
def load_models():
    n_gpu = torch.cuda.device_count()
    dev = torch.device("cuda:0" if n_gpu else "cpu")
    aux = torch.device("cuda:1" if n_gpu > 1 else ("cuda:0" if n_gpu else "cpu"))
    tok = AutoTokenizer.from_pretrained("csebuetnlp/mT5_multilingual_XLSum", use_fast=False)
    if CFG["tiny_policy"]:
        from transformers import MT5Config, MT5ForConditionalGeneration
        c = MT5Config(vocab_size=len(tok), d_model=32, d_kv=8, d_ff=64, num_layers=2, num_decoder_layers=2,
                      num_heads=4, dropout_rate=0.0, decoder_start_token_id=0, pad_token_id=0, eos_token_id=1)
        torch.manual_seed(0); policy = MT5ForConditionalGeneration(c)
        torch.manual_seed(0); ref = MT5ForConditionalGeneration(c)
    else:
        # dropout off: the log-probs used for the policy gradient must match the sampling distribution
        policy = AutoModelForSeq2SeqLM.from_pretrained(CFG["policy"], dropout_rate=0.0)
        ref = AutoModelForSeq2SeqLM.from_pretrained(CFG["policy"], dropout_rate=0.0)
    policy.to(dev); ref.to(aux).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    if dev.type == "cuda":
        policy.gradient_checkpointing_enable()
    log(f"GPUs: {n_gpu} ({', '.join(torch.cuda.get_device_name(i) for i in range(n_gpu))}); "
        f"policy on {dev}, reference + scorer on {aux}")
    return tok, policy, ref, dev, aux


def encode(tok, texts, device):
    return tok([clean_ws(t) for t in texts], max_length=CFG["max_src_tokens"], truncation=True,
               padding=True, return_tensors="pt").to(device)


@torch.no_grad()
def summarize(model, tok, texts, device, beams=None):
    model.eval()
    out = []
    for i in range(0, len(texts), CFG["eval_batch"]):
        enc = encode(tok, texts[i:i + CFG["eval_batch"]], device)
        gen = model.generate(**enc, num_beams=beams or CFG["beams"], no_repeat_ngram_size=2,
                             max_new_tokens=CFG["max_new_tokens"], length_penalty=0.6, early_stopping=True)
        out += [clean_ws(x) for x in tok.batch_decode(gen, skip_special_tokens=True)]
    return out


def token_logprobs(model, enc_ids, enc_mask, gen):
    """Log-prob of each generated token (gen[:,1:]) given the article; gen[:,0] is the decoder start."""
    logits = model(input_ids=enc_ids, attention_mask=enc_mask, decoder_input_ids=gen[:, :-1]).logits
    tgt = gen[:, 1:]
    return -F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                            reduction="none").view_as(tgt)


# ------------------------------------------------------------------ evaluation
def evaluate(name, preds, refs, ids, scorer):
    from rouge_score import rouge_scorer
    P, R, F1 = scorer(preds, refs)
    rs = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False,
                                  tokenizer=BanglaWhitespaceTokenizer())
    rows = []
    for i, (p, r) in enumerate(zip(preds, refs)):
        s = rs.score(r, p)
        rows.append({"id": ids[i], "system": name, "bertscore_p": P[i], "bertscore_r": R[i], "bertscore_f1": F1[i],
                     "rouge1_f1": s["rouge1"].fmeasure, "rouge2_f1": s["rouge2"].fmeasure,
                     "rougeL_f1": s["rougeL"].fmeasure, "words": n_words(p),
                     "summary": p, "reference": r})
    return rows


def summary_of(rows):
    df = pd.DataFrame(rows)
    out = {k: float(df[k].mean()) for k in ("bertscore_p", "bertscore_r", "bertscore_f1",
                                           "rouge1_f1", "rouge2_f1", "rougeL_f1", "words")}
    out["share_within_cap"] = float((df["words"] <= CFG["word_cap"]).mean())
    out["n"] = len(df)
    return out


def paired_stats(a, b, n_boot=5000, seed=0):
    d = np.asarray(b) - np.asarray(a)
    rng = np.random.default_rng(seed)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    res = {"mean_diff": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
           "share_improved": float((d > 0).mean())}
    try:
        from scipy.stats import wilcoxon
        res["wilcoxon_p"] = float(wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
    except Exception as e:  # pragma: no cover
        res["wilcoxon_p"] = f"n/a ({e})"
    return res


# ------------------------------------------------------------------ main
def main():
    set_seed(CFG["seed"])
    json.dump(CFG, open(os.path.join(CFG["out"], "config.json"), "w"), indent=1)
    log("config", json.dumps(CFG))
    data = load_xlsum(CFG["data"])
    log({k: len(v) for k, v in data.items()}, "articles per split")
    main150 = stratified_length_sample(data["test"], 150, 42 + 1)   # dataset.py: main uses seed + 1
    json.dump(main150["id"].tolist(), open(os.path.join(CFG["out"], "main150_ids.json"), "w"))
    test = data["test"] if not CFG["test_limit"] else data["test"].head(CFG["test_limit"])
    if CFG["test_limit"]:
        main150 = main150.head(CFG["test_limit"])
    val = data["val"].sample(n=min(CFG["val_n"], len(data["val"])), random_state=7).reset_index(drop=True)
    train = data["train"].reset_index(drop=True)

    tok, policy, ref, dev, aux = load_models()
    scorer = Scorer(aux)
    try:
        from transformers.optimization import Adafactor
        opt = Adafactor(policy.parameters(), lr=CFG["lr"], scale_parameter=False, relative_step=False,
                        warmup_init=False)
    except ImportError:
        opt = torch.optim.AdamW(policy.parameters(), lr=CFG["lr"])

    def val_score(model, device):
        preds = summarize(model, tok, val["text"].tolist(), device)
        _, _, f1 = scorer(preds, val["summary"].tolist())
        w = np.array([n_words(p) for p in preds])
        return float(f1.mean()), float(w.mean()), float((w <= CFG["word_cap"]).mean())

    f1_0, w_0, cap_0 = val_score(ref, aux)
    log(f"validation before RL: BERTScore F1 {f1_0:.4f}, words {w_0:.1f}, within cap {cap_0:.0%}")
    best = {"f1": f1_0, "update": 0}
    best_state = None
    hist = [{"update": 0, "val_f1": f1_0, "val_words": w_0, "val_within_cap": cap_0}]

    log_path = os.path.join(CFG["out"], "train_log.csv")
    fields = ["update", "reward", "bertscore_f1", "words", "kl", "loss", "sec_per_update", "minutes"]
    with open(log_path, "w", newline="") as f:
        csv.DictWriter(f, fields).writeheader()

    order = np.random.default_rng(CFG["seed"]).permutation(len(train))
    pos, update, K, B = 0, 0, CFG["k"], CFG["batch_articles"]
    while update < CFG["max_updates"] and (time.time() - T0) / 3600 < CFG["train_hours"]:
        t_up = time.time()
        stats = {"reward": [], "bertscore_f1": [], "words": [], "kl": [], "loss": []}
        for _ in range(CFG["accum"]):
            if pos + B > len(order):
                order = np.random.default_rng(CFG["seed"] + update).permutation(len(train)); pos = 0
            rows = train.iloc[order[pos:pos + B]]; pos += B
            enc = encode(tok, rows["text"].tolist(), dev)
            policy.eval()
            with torch.no_grad():
                gen = policy.generate(**enc, do_sample=True, top_k=0, top_p=1.0, temperature=CFG["temperature"],
                                      num_return_sequences=K, max_new_tokens=CFG["max_new_tokens"])
            texts = [clean_ws(x) for x in tok.batch_decode(gen, skip_special_tokens=True)]
            refs = [r for r in rows["summary"].tolist() for _ in range(K)]
            rew, f1, w = reward_fn(scorer, texts, refs)
            r = torch.tensor(rew, dtype=torch.float32, device=dev).view(B, K)
            adv = r - (r.sum(1, keepdim=True) - r) / (K - 1)          # RLOO baseline
            adv = (adv / (adv.std() + 1e-6)).view(-1)

            ids = enc["input_ids"].repeat_interleave(K, 0)
            am = enc["attention_mask"].repeat_interleave(K, 0)
            mask = (gen[:, 1:] != tok.pad_token_id).float()
            with torch.no_grad():
                ref_lp = token_logprobs(ref, ids.to(aux), am.to(aux), gen.to(aux)).to(dev)
            policy.train()
            lp = token_logprobs(policy, ids, am, gen)
            n = mask.sum(1).clamp(min=1)
            seq_lp = (lp * mask).sum(1) / n
            delta = (ref_lp - lp) * mask
            kl = ((torch.exp(delta) - delta - 1) * mask).sum(1) / n      # k3 estimator of KL(policy || ref)
            loss = -(adv * seq_lp).mean() + CFG["kl_beta"] * kl.mean()
            (loss / CFG["accum"]).backward()
            for k_, v in (("reward", rew.mean()), ("bertscore_f1", f1.mean()), ("words", w.mean()),
                          ("kl", kl.mean().item()), ("loss", loss.item())):
                stats[k_].append(float(v))
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        update += 1
        row = {k: round(float(np.mean(v)), 5) for k, v in stats.items()}
        row.update(update=update, sec_per_update=round(time.time() - t_up, 2), minutes=round((time.time() - T0) / 60, 1))
        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fields).writerow(row)
        if update % 10 == 0 or SMOKE:
            mem = (f", GPU0 peak {torch.cuda.max_memory_allocated(0) / 2**30:.1f} GB"
                   if dev.type == "cuda" else "")
            log(f"update {update}: reward {row['reward']:.4f}, F1 {row['bertscore_f1']:.4f}, "
                f"words {row['words']:.1f}, KL {row['kl']:.4f}, {row['sec_per_update']} s/update{mem}")
        if update % CFG["eval_every"] == 0:
            f1_v, w_v, cap_v = val_score(policy, dev)
            hist.append({"update": update, "val_f1": f1_v, "val_words": w_v, "val_within_cap": cap_v})
            json.dump(hist, open(os.path.join(CFG["out"], "val_history.json"), "w"), indent=1)
            tag = ""
            if f1_v > best["f1"] and cap_v >= 0.9:
                best = {"f1": f1_v, "update": update}
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in policy.state_dict().items()}
                tag = "  <- new best"
            log(f"validation @ {update}: BERTScore F1 {f1_v:.4f}, words {w_v:.1f}, within cap {cap_v:.0%}{tag}")

    log(f"training stopped after {update} updates; best validation F1 {best['f1']:.4f} at update {best['update']}")
    if best_state is not None:
        policy.load_state_dict(best_state)
    else:
        log("RL never beat the starting model on validation; the final evaluation uses the starting weights")
        policy.load_state_dict(ref.state_dict())
    if not CFG["tiny_policy"]:
        policy.save_pretrained(os.path.join(CFG["out"], "best_model"), safe_serialization=True)
        tok.save_pretrained(os.path.join(CFG["out"], "best_model"))

    # ---------------- final evaluation: starting model vs RL model, same decoding ----------------
    report = {"best_update": best["update"], "val_history": hist, "config": CFG}
    for split_name, df in (("main150", main150), ("test", test)):
        texts, refs, ids = df["text"].tolist(), df["summary"].tolist(), df["id"].tolist()
        rows_base = evaluate("mT5_XLSum_start", summarize(ref, tok, texts, aux), refs, ids, scorer)
        rows_rl = evaluate("mT5_XLSum_RL", summarize(policy, tok, texts, dev), refs, ids, scorer)
        pd.DataFrame(rows_base + rows_rl).to_csv(os.path.join(CFG["out"], f"{split_name}_by_article.csv"),
                                                 index=False, encoding="utf-8-sig")
        report[split_name] = {
            "start": summary_of(rows_base), "rl": summary_of(rows_rl),
            "bertscore_f1_diff": paired_stats([r["bertscore_f1"] for r in rows_base],
                                              [r["bertscore_f1"] for r in rows_rl]),
            "rougeL_diff": paired_stats([r["rougeL_f1"] for r in rows_base], [r["rougeL_f1"] for r in rows_rl]),
        }
        s, r_ = report[split_name]["start"], report[split_name]["rl"]
        d = report[split_name]["bertscore_f1_diff"]
        log(f"{split_name} (n={s['n']}): BERTScore F1 {s['bertscore_f1']:.4f} -> {r_['bertscore_f1']:.4f} "
            f"(diff {d['mean_diff']:+.4f}, 95% CI [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}], p={d['wilcoxon_p']}); "
            f"ROUGE-L {s['rougeL_f1']:.4f} -> {r_['rougeL_f1']:.4f}; words {s['words']:.1f} -> {r_['words']:.1f}")
        json.dump(report, open(os.path.join(CFG["out"], "report.json"), "w"), indent=1)
    log("done; outputs in", CFG["out"])


if __name__ == "__main__":
    main()
