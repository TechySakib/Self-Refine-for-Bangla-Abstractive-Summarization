"""Kaggle session orchestrator for V3.9.5.

  P1 (one session): environment, data (>= 1,000 train articles), zero-shot + context ablation,
                    two-GPU SFT, vLLM evaluation of the SFT checkpoints, validation-only selection,
                    locked-test generation for zero-shot and the selected SFT checkpoint.
  P2 (one session, attaches P1): merge SFT -> KL-regularised GRPO (Unsloth rollouts, NLI reward) ->
                    evaluation of GRPO checkpoints vs the merged SFT model, validation-only selection.
  P3 (one session, attaches P1 [+ P2]): CAG+RAG self-refinement (SR0 vs SR1, NLI gate) on
                    validation, method frozen, then test; BERTScore, paired tests, final tables.
  smoke: P1 -> P2 -> P3 with tiny sizes in one session, to test every code path.

  P3b (attaches P1): as P3, but the original Qwen3-8B critiques and revises the SFT drafts.

python -m v395.run_part --part p1|p2|p3|p3b|smoke|report
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

SESSION_START = time.time()
CODE_ROOT = Path(__file__).resolve().parents[1]
STATUS = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": []}

VLLM_VERSION = "0.26.0"           # newest vLLM that pins torch==2.11.0 (the Kaggle image's torch)
BNB_VERSION = "0.50.2"            # vLLM's 4-bit loader needs bitsandbytes>=0.48.1; ships CUDA 13.0 binaries
PINNED_NO_DEPS = ["unsloth==2026.12.3", "unsloth-zoo==2026.12.2", "trl==1.13.0", "bert-score==0.3.13",
                  f"bitsandbytes=={BNB_VERSION}"]


def elapsed_h():
    return (time.time() - SESSION_START) / 3600


def log(msg):
    print(f"[{elapsed_h():5.2f}h] {msg}", flush=True)


def save_status(C):
    STATUS["elapsed_h"] = round(elapsed_h(), 3)
    (C.REPORT_DIR / f"status_{STATUS.get('part', 'x')}.json").write_text(json.dumps(STATUS, indent=2, default=str))


def sh(cmd, C, name, env=None, check=True):
    """Run a command, stream its output, keep a log file, record the step."""
    t0 = time.time()
    full_env = dict(os.environ)
    full_env["PYTHONPATH"] = str(CODE_ROOT) + os.pathsep + full_env.get("PYTHONPATH", "")
    full_env.setdefault("TOKENIZERS_PARALLELISM", "false")
    full_env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    full_env.update(env or {})
    log(f"RUN {name}: {' '.join(map(str, cmd))[:300]}")
    logdir = C.WORK / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    with open(logdir / f"{name}.log", "w", encoding="utf-8") as fh:
        p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env=full_env, bufsize=1, cwd=str(CODE_ROOT))
        for line in p.stdout:
            sys.stdout.write(line)
            fh.write(line)
        rc = p.wait()
    STATUS["steps"].append({"name": name, "rc": rc, "minutes": round((time.time() - t0) / 60, 1)})
    save_status(C)
    log(f"END {name}: rc={rc} in {(time.time() - t0) / 60:.1f} min")
    if check and rc != 0:
        raise RuntimeError(f"step {name} failed with rc={rc}; see logs/{name}.log")
    return rc


def sh_watched(cmd, C, name, env=None):
    """Run a resumable command that updates a heartbeat file. If it stalls (or crashes), kill its whole
    process group and start it again; it continues from its own checkpoint."""
    C.SCRATCH.mkdir(parents=True, exist_ok=True)
    (C.WORK / "logs").mkdir(parents=True, exist_ok=True)
    hb = C.SCRATCH / f"heartbeat_{name}"
    for attempt in range(1, C.REFINE_MAX_ATTEMPTS + 1):
        t0 = time.time()
        full_env = dict(os.environ)
        full_env["PYTHONPATH"] = str(CODE_ROOT) + os.pathsep + full_env.get("PYTHONPATH", "")
        full_env.setdefault("TOKENIZERS_PARALLELISM", "false")
        full_env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        full_env.update(env or {})
        full_env["V395_HEARTBEAT"] = str(hb)
        if attempt >= 3:  # in case one particular batch triggers the hang, change the batch composition
            full_env["REFINE_MICROBATCH"] = "4"
        hb.write_text(str(t0))
        log(f"RUN {name} (attempt {attempt}): {' '.join(map(str, cmd))[:300]}")
        p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", env=full_env, bufsize=1, cwd=str(CODE_ROOT),
                             start_new_session=True)

        def pump(p=p, attempt=attempt):
            with open(C.WORK / "logs" / f"{name}_attempt{attempt}.log", "w", encoding="utf-8") as fh:
                for line in p.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    fh.write(line)
                    fh.flush()

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        stalled = False
        while p.poll() is None:
            time.sleep(2)
            if time.time() - hb.stat().st_mtime > C.REFINE_STALL_SECONDS:
                stalled = True
                break
        # vLLM workers outlive a killed parent and would keep the GPU memory, so end the whole group.
        if hasattr(os, "killpg"):
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif p.poll() is None:
            p.kill()
        rc = p.wait()
        reader.join(timeout=30)
        STATUS["steps"].append({"name": name, "attempt": attempt, "rc": rc, "stalled": stalled,
                                "minutes": round((time.time() - t0) / 60, 1)})
        save_status(C)
        log(f"END {name} (attempt {attempt}): rc={rc} stalled={stalled} in {(time.time() - t0) / 60:.1f} min")
        if rc == 0 and not stalled:
            return
        time.sleep(15)  # let the driver release the GPU memory
    raise RuntimeError(f"step {name} failed {C.REFINE_MAX_ATTEMPTS} times; see logs/{name}_attempt*.log")


def sh_parallel(specs, C):
    """specs: list of (cmd, name, env). Runs them concurrently (one per GPU)."""
    procs = []
    for cmd, name, env in specs:
        full_env = dict(os.environ)
        full_env["PYTHONPATH"] = str(CODE_ROOT) + os.pathsep + full_env.get("PYTHONPATH", "")
        full_env.setdefault("TOKENIZERS_PARALLELISM", "false")
        full_env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        full_env.update(env or {})
        (C.WORK / "logs").mkdir(parents=True, exist_ok=True)
        fh = open(C.WORK / "logs" / f"{name}.log", "w", encoding="utf-8")
        log(f"RUN (parallel) {name}")
        procs.append((name, subprocess.Popen([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT, text=True,
                                             env=full_env, cwd=str(CODE_ROOT)), fh, time.time()))
    failed = []
    for name, p, fh, t0 in procs:
        rc = p.wait()
        fh.close()
        STATUS["steps"].append({"name": name, "rc": rc, "minutes": round((time.time() - t0) / 60, 1)})
        tail = (C.WORK / "logs" / f"{name}.log").read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
        print(f"----- {name} (rc={rc}) last lines -----\n" + "\n".join(tail), flush=True)
        if rc != 0:
            failed.append(name)
    save_status(C)
    if failed:
        raise RuntimeError(f"parallel steps failed: {failed}")


def setup_env(C):
    import importlib.metadata as md

    def ver(n):
        try:
            return md.version(n)
        except md.PackageNotFoundError:
            return None

    torch_before = ver("torch")
    if ver("vllm") != VLLM_VERSION:
        sh([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--disable-pip-version-check",
            f"vllm=={VLLM_VERSION}"], C, "pip_vllm")
    need = [p for p in PINNED_NO_DEPS if ver(p.split("==")[0]) != p.split("==")[1]]
    if need:
        sh([sys.executable, "-m", "pip", "install", "--no-deps", "--no-cache-dir", "--disable-pip-version-check", *need],
           C, "pip_pinned")
    env = {n: ver(n) for n in ["torch", "transformers", "vllm", "unsloth", "unsloth-zoo", "trl", "peft",
                               "bitsandbytes", "accelerate", "bert-score", "flashinfer-python", "datasets"]}
    env["python"] = sys.version.split()[0]
    if env["torch"] != torch_before:
        raise RuntimeError(f"torch changed during install: {torch_before} -> {env['torch']}")
    STATUS["env"] = env
    (C.REPORT_DIR / "env.json").write_text(json.dumps(env, indent=2))
    log(f"environment: {env}")


def prefetch(C):
    """Download every model once in the main process so parallel GPU jobs never race on the HF cache."""
    from huggingface_hub import snapshot_download
    t0 = time.time()
    for repo in (C.BASE_MODEL_BNB, C.BASE_MODEL_FP16, C.NLI_MODEL, C.BERTSCORE_MODEL):
        try:
            snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "tokenizer*",
                                                    "*.jinja", "spm*", "sentencepiece*"])
        except Exception as exc:  # each job downloads on demand anyway; record and continue
            STATUS.setdefault("prefetch_errors", []).append(f"{repo}: {type(exc).__name__}: {str(exc)[:300]}")
            log(f"prefetch failed for {repo}: {exc}")
    log(f"prefetched models in {time.time() - t0:.0f}s")


def py(module, *args):
    return [sys.executable, "-m", f"v395.{module}", *args]


def write_jobs(C, name, base, jobs, gpu_util=None):
    spec = {"base": base, "jobs": jobs}
    if gpu_util:
        spec["gpu_util"] = gpu_util
    path = C.RUNS_DIR / "jobs" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=2))
    return path


def raw_path(C, stage, split):
    return C.PRED_DIR / "raw" / f"{stage}__{split}.jsonl"


def job(C, stage, split, adapter=None, mode="cag_rag", limit=None):
    return {"stage": stage, "split": split, "adapter": str(adapter) if adapter else None, "context_mode": mode,
            "out": str(raw_path(C, stage, split)), "limit": limit}


def run_gen_parallel(C, base, jobs0, jobs1, tag):
    """All jobs in one vLLM engine (16-bit model, tensor parallel over both T4s); the engine is
    initialised once and the LoRA adapters are swapped per job."""
    jobs = pending(C, list(jobs0) + list(jobs1))
    if not jobs:
        return
    p = write_jobs(C, tag, base, jobs)
    sh(py("gen", "--jobs", p), C, f"gen_{tag}", env={"CUDA_VISIBLE_DEVICES": "0,1"})


def score(C, stages_splits, name, bertscore=True):
    paths = [raw_path(C, s, sp) for s, sp in stages_splits]
    args = ["--raw", *map(str, paths), "--device", "cuda:0"]
    if bertscore:
        args.append("--bertscore")
    sh(py("score", *args), C, f"score_{name}", env={"CUDA_VISIBLE_DEVICES": "0"})


def best_stage(C, split, candidates):
    aggs = json.loads((C.REPORT_DIR / "aggregates.json").read_text(encoding="utf-8"))[split]
    ranked = sorted(candidates, key=lambda s: aggs[s]["selection_score"], reverse=True)
    return ranked[0], {s: aggs[s]["selection_score"] for s in candidates}


def find_input_work(marker_rel):
    """Find an attached previous part's WORK dir (Kaggle mounts kernel outputs under /kaggle/input)."""
    root = Path("/kaggle/input")
    hits = sorted(root.rglob(marker_rel)) if root.exists() else []
    for h in hits:
        work = h
        for _ in Path(marker_rel).parts:
            work = work.parent
        return work
    return None


def import_previous(C, prev_work):
    """Copy data, scored predictions, reports and small run metadata from an earlier part."""
    for sub in ("data", "predictions", "reports"):
        src = prev_work / sub
        if src.exists():
            shutil.copytree(src, C.WORK / sub, dirs_exist_ok=True)
    log(f"imported previous outputs from {prev_work}")


def import_resume(C, marker):
    """If an earlier (crashed) run of the same part is attached, reuse its completed work."""
    root = Path("/kaggle/input")
    for hit in (sorted(root.rglob(marker)) if root.exists() else []):
        work = hit
        for _ in Path(marker).parts:
            work = work.parent
        for sub in ("data", "runs", "predictions"):
            if (work / sub).exists():
                shutil.copytree(work / sub, C.WORK / sub, dirs_exist_ok=True)
        STATUS["resumed_from"] = str(work)
        log(f"RESUME: reusing completed work from {work}")
        return work
    return None


def n_lines(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip())
    except FileNotFoundError:
        return -1


def pending(C, jobs):
    """Drop generation jobs whose raw output already exists with the full number of rows."""
    out = []
    for j in jobs:
        expected = j.get("limit") or n_lines(C.DATA_DIR / f"{j['split']}.jsonl")
        if n_lines(j["out"]) == expected:
            log(f"skip (already generated): {j['stage']} / {j['split']}")
        else:
            out.append(j)
    return out


# ===================================================================================== parts
def part_p1(C, smoke=False):
    lim_gen = 16 if smoke else None
    if not smoke:
        import_resume(C, "runs/sft/checkpoints.json")
    if (C.DATA_DIR / "train.jsonl").exists() and (C.DATA_DIR / "data_audit.json").exists():
        log("data already prepared (resume): reusing the same rows")
    else:
        sh(py("data"), C, "data_prep")
    zs = [job(C, "zero_shot", "validation", limit=lim_gen),
          job(C, "zero_shot_rag_only", "validation", mode="rag_only", limit=lim_gen)]
    zs1 = [job(C, "zero_shot_cag_only", "validation", mode="cag_only", limit=lim_gen),
           job(C, "zero_shot", "test", limit=lim_gen)]
    run_gen_parallel(C, C.VLLM_MODEL, zs, zs1, "p1_zero_shot")
    sft_dir = C.RUNS_DIR / "sft"
    sft_args = ["--out", sft_dir, "--max_hours", "0.4" if smoke else os.environ.get("SFT_MAX_HOURS", "6.5")]
    if smoke:
        sft_args += ["--limit", "48", "--epochs", "1", "--grad_accum", "2"]
    if (sft_dir / "sft_meta.json").exists():
        log("SFT already complete (resume): skipping training")
    else:
        sh(["torchrun", "--standalone", "--nproc_per_node", "2", "-m", "v395.sft_train", *sft_args], C, "sft")
    ckpts = json.loads((sft_dir / "checkpoints.json").read_text())
    names = [f"sft_step{c['step']:04d}" for c in ckpts]
    jobs = [job(C, n, "validation", adapter=c["dir"], limit=lim_gen) for n, c in zip(names, ckpts)]
    run_gen_parallel(C, C.VLLM_MODEL, jobs[0::2], jobs[1::2], "p1_sft_val")
    score(C, [("zero_shot", "validation"), ("zero_shot_rag_only", "validation"), ("zero_shot_cag_only", "validation"),
              ("zero_shot", "test")] + [(n, "validation") for n in names], "p1_val")
    best, scores = best_stage(C, "validation", names)
    best_dir = ckpts[names.index(best)]["dir"]
    sel = {"selected_sft_stage": best, "selected_sft_adapter": best_dir, "validation_selection_scores": scores,
           "zero_shot_validation_score": best_stage(C, "validation", ["zero_shot"])[1]["zero_shot"],
           "rule": "highest validation selection score (V3.9.4 weights with NLI support); test not used"}
    (C.REPORT_DIR / "selection_p1.json").write_text(json.dumps(sel, indent=2))
    log(f"selected SFT checkpoint: {best} {scores}")
    shutil.copytree(best_dir, C.RUNS_DIR / "sft_selected", dirs_exist_ok=True)
    run_gen_parallel(C, C.VLLM_MODEL, [job(C, "sft_selected", "test", adapter=best_dir, limit=lim_gen)], [],
                     "p1_sft_test")
    score(C, [("sft_selected", "test")], "p1_test")
    report(C, [("zero_shot", "sft_selected", "test"), ("zero_shot", best, "validation"),
               ("zero_shot_rag_only", "zero_shot", "validation"), ("zero_shot_cag_only", "zero_shot", "validation")])


def part_p2(C, smoke=False):
    lim_gen = 16 if smoke else None
    if not smoke:
        prev = find_input_work("runs/sft_selected/adapter_config.json")
        if prev is None:
            raise FileNotFoundError("attach the P1 kernel output (runs/sft_selected not found)")
        import_previous(C, prev)
        sel = json.loads((C.REPORT_DIR / "selection_p1.json").read_text())
        adapter = prev / "runs" / "sft_selected"
    else:
        adapter = C.RUNS_DIR / "sft_selected"
    if not smoke:
        import_resume(C, "runs/grpo/checkpoints.json")
    merged = C.SCRATCH / "merged_sft"
    sh(py("merge", "--adapter", adapter, "--out", merged), C, "merge_sft")
    grpo_dir = C.RUNS_DIR / "grpo"
    g_args = ["--merged", merged, "--out", grpo_dir, "--max_hours", "0.4" if smoke else os.environ.get("GRPO_MAX_HOURS", "5.5")]
    if smoke:
        g_args += ["--prompts", "8", "--prompts_per_step", "2"]
    if (grpo_dir / "grpo_meta.json").exists():
        log("GRPO already complete (resume): skipping training")
    else:
        sh(["torchrun", "--standalone", "--nproc_per_node", "2", "-m", "v395.grpo_train", *g_args], C, "grpo",
           env={"CUDA_VISIBLE_DEVICES": "0,1"})
    ckpts = json.loads((grpo_dir / "checkpoints.json").read_text())
    names = [f"grpo_step{c['step']:04d}" for c in ckpts]
    jobs = [job(C, "sft_merged", "validation", limit=lim_gen)] + \
           [job(C, n, "validation", adapter=c["dir"], limit=lim_gen) for n, c in zip(names, ckpts)]
    run_gen_parallel(C, str(merged), jobs[0::2], jobs[1::2], "p2_val")
    score(C, [("sft_merged", "validation")] + [(n, "validation") for n in names], "p2_val")
    best_grpo, grpo_scores = best_stage(C, "validation", names)
    final, all_scores = best_stage(C, "validation", ["sft_merged"] + names)
    best_dir = ckpts[names.index(best_grpo)]["dir"]
    shutil.copytree(best_dir, C.RUNS_DIR / "grpo_selected", dirs_exist_ok=True)
    sel = {"best_grpo_stage": best_grpo, "best_grpo_adapter": str(C.RUNS_DIR / "grpo_selected"),
           "final_model": "grpo" if final != "sft_merged" else "sft", "validation_selection_scores": all_scores,
           "rule": "highest validation selection score among merged SFT and GRPO checkpoints; test not used"}
    (C.REPORT_DIR / "selection_p2.json").write_text(json.dumps(sel, indent=2))
    log(f"P2 selection: {sel}")
    run_gen_parallel(C, str(merged), [job(C, "sft_merged", "test", limit=lim_gen)],
                     [job(C, "grpo_selected", "test", adapter=best_dir, limit=lim_gen)], "p2_test")
    score(C, [("sft_merged", "test"), ("grpo_selected", "test")], "p2_test")
    report(C, [("sft_merged", best_grpo, "validation"), ("sft_merged", "grpo_selected", "test"),
               ("zero_shot", "grpo_selected", "test")])


def part_p3(C, smoke=False, base_refine=False):
    """base_refine (part p3b): the adapter writes the drafts and the original Qwen3-8B critiques and revises.
    In p3 the SFT adapter did all three steps and returned every validation summary unchanged."""
    lim = 8 if smoke else None
    p2_sel = None
    if not smoke:
        prev1 = find_input_work("runs/sft_selected/adapter_config.json")
        if prev1 is None:
            raise FileNotFoundError("attach the P1 kernel output")
        import_previous(C, prev1)
        prev2 = find_input_work("runs/grpo_selected/adapter_config.json")
        if prev2 is not None:
            import_previous(C, prev2)
            p2_sel = json.loads((prev2 / "reports" / "selection_p2.json").read_text())
            grpo_adapter = prev2 / "runs" / "grpo_selected"
        sft_adapter = prev1 / "runs" / "sft_selected"
    else:
        p2_sel = json.loads((C.REPORT_DIR / "selection_p2.json").read_text())
        grpo_adapter = C.RUNS_DIR / "grpo_selected"
        sft_adapter = C.RUNS_DIR / "sft_selected"
    if p2_sel and p2_sel["final_model"] == "grpo":
        merged = C.SCRATCH / "merged_sft"
        sh(py("merge", "--adapter", sft_adapter, "--out", merged), C, "merge_sft_p3")
        base, adapter, tag = str(merged), str(grpo_adapter), "final_grpo"
    else:
        base, adapter, tag = C.VLLM_MODEL, str(sft_adapter), "final_sft"
    sel_name = "selection_p3.json"
    if base_refine:
        tag, sel_name = tag + "_baseref", "selection_p3b.json"
    if not smoke:  # reuse finished articles from an attached, interrupted P3 run of the same model
        for hit in sorted(Path("/kaggle/input").rglob(f"refine_ckpt/{tag}_*.jsonl")):
            (C.WORK / "refine_ckpt").mkdir(parents=True, exist_ok=True)
            shutil.copy(hit, C.WORK / "refine_ckpt" / hit.name)
            log(f"RESUME: reusing refinement checkpoint {hit}")
    common = ["--base", base, "--adapter", adapter, "--tag", tag, "--bertscore"]
    if lim:
        common += ["--limit", str(lim)]
    if base_refine:
        common.append("--refine_with_base")
    done = None if smoke else find_input_work(f"reports/refinement_{tag}_validation.json")
    if done is not None:  # resume: an earlier P3 finished validation refinement with this model
        import_previous(C, done)
        log("validation refinement already complete (resume): skipping")
    else:
        sh_watched(py("refine_main", "--split", "validation", *common), C, "refine_val", env={"CUDA_VISIBLE_DEVICES": "0,1"})
    add_refine_bertscore(C, tag, "validation")
    best, scores = best_stage(C, "validation", [f"{tag}_draft", f"{tag}_sr0", f"{tag}_sr1"])
    sel = {"final_model_tag": tag, "base": base, "adapter": adapter, "selected_refinement": best,
           "validation_selection_scores": scores,
           "rule": "refinement method frozen on validation before any test refinement"}
    (C.REPORT_DIR / sel_name).write_text(json.dumps(sel, indent=2))
    log(f"P3 refinement selection (validation): {sel}")
    val_info = json.loads((C.REPORT_DIR / f"refinement_{tag}_validation.json").read_text(encoding="utf-8"))
    if base_refine and not any(a["changed"] for a in val_info["acceptance"].values()):
        log("no validation summary was changed: test refinement skipped to save GPU time")
        report(C, [])
        return
    sh_watched(py("refine_main", "--split", "test", *common), C, "refine_test", env={"CUDA_VISIBLE_DEVICES": "0,1"})
    add_refine_bertscore(C, tag, "test")
    comps = [(f"{tag}_draft", f"{tag}_sr0", "validation"), (f"{tag}_draft", f"{tag}_sr1", "validation"),
             (f"{tag}_draft", f"{tag}_sr0", "test"), (f"{tag}_draft", f"{tag}_sr1", "test"),
             ("zero_shot", f"{tag}_draft", "test"), ("zero_shot", best, "test"), ("zero_shot", "sft_selected", "test"),
             ("sft_merged", "grpo_selected", "test")]
    report(C, comps)


def part_report(C):
    """CPU only: merge every attached part's outputs (P1, P2, P3) and rebuild the final tables."""
    found = []
    for marker in ("reports/selection_p1.json", "reports/selection_p2.json", "reports/selection_p3.json",
                   "reports/selection_p3b.json"):
        root = Path("/kaggle/input")
        for hit in (sorted(root.rglob(marker)) if root.exists() else []):
            work = hit.parent.parent
            if work not in found:
                import_previous(C, work)
                found.append(work)
    if not found:
        raise FileNotFoundError("attach at least the P1 output")
    sels = {}
    for k in ("p1", "p2", "p3", "p3b"):
        f = C.REPORT_DIR / f"selection_{k}.json"
        if f.exists():
            sels[k] = json.loads(f.read_text())
    tag = sels.get("p3", {}).get("final_model_tag", "final_sft")
    comps = [("zero_shot", "sft_selected", "test"), ("zero_shot_rag_only", "zero_shot", "validation"),
             ("zero_shot_cag_only", "zero_shot", "validation"), ("sft_merged", "grpo_selected", "test"),
             ("zero_shot", "grpo_selected", "test"), (f"{tag}_draft", f"{tag}_sr0", "test"),
             (f"{tag}_draft", f"{tag}_sr1", "test"), (f"{tag}_draft", f"{tag}_sr0", "validation"),
             (f"{tag}_draft", f"{tag}_sr1", "validation")]
    if sels.get("p3"):
        comps.append(("zero_shot", sels["p3"]["selected_refinement"], "test"))
    if sels.get("p3b"):
        t = sels["p3b"]["final_model_tag"]
        comps += [(f"{t}_draft", f"{t}_{m}", split) for split in ("validation", "test")
                  for m in ("sr0", "sr1", "sr0_ungated", "sr1_ungated")]
    report(C, comps)
    (C.REPORT_DIR / "selections_all.json").write_text(json.dumps(sels, indent=2))


def add_refine_bertscore(C, tag, split):
    files = [C.PRED_DIR / "scored" / f"{tag}_{m}__{split}.jsonl"
             for m in ("draft", "sr0", "sr1", "sr0_ungated", "sr1_ungated")]
    files = [str(f) for f in files if f.exists()]
    if files:
        sh(py("score", "--rescore", *files, "--device", "cuda:0"), C, f"bertscore_{tag}_{split}",
           env={"CUDA_VISIBLE_DEVICES": "0"})


def report(C, comparisons):
    from v395.report import build
    build(comparisons=comparisons)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["p1", "p2", "p3", "p3b", "smoke", "report"])
    args = ap.parse_args()
    if args.part == "smoke":
        os.environ.setdefault("GRPO_POOL", "16")
    from v395 import config as C
    STATUS["part"] = args.part
    STATUS["config"] = C.as_dict()
    try:
        if args.part == "report":
            part_report(C)
            STATUS["result"] = "complete"
            return
        setup_env(C)
        prefetch(C)
        if args.part == "p1":
            part_p1(C)
        elif args.part == "p2":
            part_p2(C)
        elif args.part == "p3":
            part_p3(C)
        elif args.part == "p3b":
            part_p3(C, base_refine=True)
        else:
            part_p1(C, smoke=True)
            part_p2(C, smoke=True)
            part_p3(C, smoke=True)
        STATUS["result"] = "complete"
    except Exception as exc:
        import traceback
        STATUS["result"] = "failed"
        STATUS["error"] = f"{type(exc).__name__}: {exc}"
        STATUS["traceback"] = traceback.format_exc()
        raise
    finally:
        save_status(C)
        for junk in (C.RUNS_DIR / "sft" / "trainer_tmp", C.RUNS_DIR / "grpo" / "trainer_tmp"):
            shutil.rmtree(junk, ignore_errors=True)
        log(f"part {args.part} finished: {STATUS.get('result')}")


if __name__ == "__main__":
    main()
