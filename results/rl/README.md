# RL fine-tuning for BERTScore: run 1 results

Produced by [`kaggle_rl/rl_bertscore.py`](../../kaggle_rl/rl_bertscore.py), Kaggle kernel
`mdazmineaminmormo/bangla-rl-bertscore` version 2 (2x Tesla T4, 4 Dec 2026). The trained model is not stored here;
it is in that kernel's output (`rl_out/best_model`).

## Setup

- **Policy:** `csebuetnlp/mT5_multilingual_XLSum` (mT5-base, already fine-tuned on XL-Sum).
- **Data:** XL-Sum Bangla v2.0. RL on the train split (8,102 articles); checkpoint chosen on 200 validation articles;
  evaluated on the test split (1,012 articles) and on the project's 150-article main sample (`main150_ids.json`,
  drawn with `dataset.py`'s sampler, seed 43). Raw article text, not the manually cleaned `main_cleaned` version.
- **Reward:** BERTScore F1 (`xlm-roberta-base`, same settings as `scripts/calculate_bertscore.py`), minus penalties
  for more than 28 words, fewer than 8 words, and repeated trigrams.
- **Algorithm:** RLOO (4 samples per article), KL penalty 0.05 to the starting model, Adafactor lr 1e-5,
  8 articles per update. 1,926 updates in 8.5 h; best validation checkpoint at update 900.
- **Decoding for evaluation:** beam 4, `no_repeat_ngram_size=2`, identical for both models.

## Results

| | Test, start | Test, RL | main150, start | main150, RL |
|---|---|---|---|---|
| BERTScore F1 | 0.8794 | **0.8816** | 0.8814 | 0.8831 |
| BERTScore precision | 0.8902 | 0.8951 | 0.8938 | 0.8991 |
| BERTScore recall | 0.8693 | 0.8689 | 0.8698 | 0.8680 |
| ROUGE-1 F1 | 0.5627 | 0.5594 | 0.5737 | 0.5653 |
| ROUGE-2 F1 | 0.3090 | 0.3157 | 0.3227 | 0.3279 |
| ROUGE-L F1 | 0.4009 | 0.4041 | 0.4103 | 0.4123 |
| Words per summary | 14.4 | 13.0 | 14.7 | 12.8 |

BERTScore F1 difference (RL minus start), paired:

- **Test (n = 1,012):** +0.0022, 95% bootstrap CI [+0.0013, +0.0030], Wilcoxon p = 1.8e-7. Significant.
- **main150 (n = 150):** +0.0017, 95% CI [-0.0006, +0.0039], p = 0.085. Not significant at this sample size.

Articles whose two summaries are word-for-word identical count as ties. (`report.json` was computed before this
correction: there, separate BERTScore batches gave some identical pairs differences of about 1e-7, so its Wilcoxon
p-values are 1.9e-7 and 0.082; means and CIs are unchanged.)

## Observations

- The gain comes mostly from **precision**: RL summaries are about 1.5 words shorter and leave out loosely related
  details. Recall is flat or slightly lower, and some summaries lose real information.
- No reward hacking was found: no empty summaries, no repetition, every summary within 28 words. 196 of the 1,012
  test summaries (19%) are identical to the starting model's; of the other 816, 473 scored higher on BERTScore F1
  and 343 lower.
- Training became unstable after about 1,000 updates: the training reward fell from about 0.89 to 0.85 and the KL
  to the starting model rose to 4-5. The KL penalty (0.05) was too weak. The reported numbers use the update-900
  checkpoint, selected on validation before the decline.
- These numbers are not directly comparable with the Gemini pilot (BERTScore F1 0.874): that was 20 validation
  articles with cleaned text.

## Files

| File | Contents |
|---|---|
| `report.json` | All metrics above, paired statistics, validation history, run configuration |
| `test_by_article.csv`, `main150_by_article.csv` | Per-article scores and summaries for both models, with references |
| `train_log.csv` | Per-update reward, BERTScore F1, words, KL, loss, time |
| `val_history.json` | Validation BERTScore F1 every 150 updates |
| `progress.txt` | Full run log |
| `config.json` | Run configuration |
| `main150_ids.json` | IDs of the 150 main-sample test articles |
