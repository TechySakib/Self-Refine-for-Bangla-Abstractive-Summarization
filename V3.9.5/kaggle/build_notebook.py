"""Build a self-contained Kaggle notebook (v3.9.5.ipynb) from the v395 package.

Each module becomes a %%writefile cell, followed by one cell that runs a chosen part. The notebook is
equivalent to the kernel bootstrap + code dataset used for the CLI runs.
Usage: python kaggle/build_notebook.py   (from the V3.9.5 folder)
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["__init__", "config", "v394_helpers", "prompts", "data", "nli", "metrics", "gen", "score", "sft_train",
         "merge", "grpo_train", "refine", "refine_main", "report", "run_part"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}


cells = [md("""# Bangla Self-Refinement — V3.9.5 (CAG+RAG, SFT-main, vLLM, KL-GRPO, mDeBERTa NLI)

Settings: **Accelerator = GPU T4 x2**, **Internet on**, input dataset `nusratjmim/xslumdata`.
Run the cells top to bottom. The last cell chooses the part:

* `p1` – data (1,200 train / 512 GRPO pool / 128 val / 256 test), zero-shot + context ablation, SFT, checkpoint selection
* `p2` – attach the P1 output; merge SFT, GRPO with KL to the SFT policy, selection
* `p3b` – attach P1; SFT drafts, original Qwen3-8B critiques and revises with the mDeBERTa NLI gate, final tables
* `p3` – older variant: the SFT adapter also refines (it changed no summaries)
* `smoke` – the whole pipeline with tiny sizes (allow 1-2 hours)

See `README.md` in the V3.9.5 folder for the design and the six requested changes.
""")]
cells.append(code("import os\nos.makedirs('/kaggle/working/code/v395', exist_ok=True)\n"))
for name in ORDER:
    src = (ROOT / "v395" / f"{name}.py").read_text(encoding="utf-8")
    cells.append(code(f"%%writefile /kaggle/working/code/v395/{name}.py\n{src}"))
cells.append(code("""PART = "p1"   # p1 | p2 | p3b | p3 | smoke | report
import subprocess, sys
proc = subprocess.Popen([sys.executable, "-m", "v395.run_part", "--part", PART], cwd="/kaggle/working/code",
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:          # stream the run's output into this cell
    print(line, end="", flush=True)
print("exit code", proc.wait())
"""))
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"},
                                   "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}},
      "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "v3.9.5.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", out, len(cells), "cells")
