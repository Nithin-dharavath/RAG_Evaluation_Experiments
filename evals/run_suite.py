# evals/run_suite.py
"""
run_suite.py -- the orchestrator.

Runs the FULL eval suite (quality + safety + operational) against ONE pipeline,
flattens every metric into a dotted id, stamps run metadata, and writes a
snapshot JSON. That snapshot is the atomic unit regression testing compares.

How it works:
  - The operational evals (ops_eval.py) accept the pipeline as an argument, so
    they measure the exact pipeline built here.
  - The quality/safety evals are standalone scripts: they call
    deepeval.evaluate() at import time and print their report. We execute each
    one with runpy, capture the EvaluationResult that evaluate() returns, and
    flatten its per-metric pass/score data into the same dotted id space.
  - Each script runs in its own namespace, so one failure is recorded as a
    metric instead of aborting the whole suite.

    python -m evals.run_suite                          -> baselines/candidate.json
    python -m evals.run_suite --baseline               -> baselines/baseline.json
    python -m evals.run_suite --out path.json          -> custom output path
    python -m evals.run_suite --label "k=10 + reranker"  (describe the change)
    python -m evals.run_suite --quiet                  -> suppress ops/safety chatter
"""

# ============================================================
# 1. IMPORTS & ENV
# ============================================================
import argparse
import hashlib
import json
import os
import runpy
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import deepeval
from dotenv import load_dotenv

from Src.rag_eval_project.rag_pipeline import rag_pipeline, retriever
from evals import ops_eval

load_dotenv()

EVALS_DIR = Path(__file__).resolve().parent


# ============================================================
# 2. CONFIG
# ============================================================
BASELINE_PATH  = "baselines/baseline.json"
CANDIDATE_PATH = "baselines/candidate.json"

# (namespace, script filename) for every standalone eval script in evals/.
# quality: retriever -> generator -> pipeline -> application
# safety : toxicity + leakage
EVAL_SCRIPTS = [
    ("retriever",   "retriever_eval.py"),
    ("generator",   "generator_eval.py"),
    ("pipeline",    "rag_eval.py"),
    ("application", "application_eval.py"),
    ("safety",      "safety_toxcity.py"),
    ("leakage",     "leakage_eval.py"),
]


# ============================================================
# 3. FLATTENING  (every eval -> dotted metric ids)
# ============================================================
# Every source is normalized to a single 3-level id space:
# "<namespace>.<source>.<stat>", e.g.
#   retriever.contextual_recall.pass_rate
#   safety.toxicity.pass_rate
#   ops.latency.e2e_p95_ms
# `_summarize_evaluations` flattens deepeval EvaluationResults; `flatten_nested`
# and `prefix_flat` handle dict-shaped summaries.
# These strings are the metric ids the registry + compare.py will key on.
def _slug(name):
    return name.strip().lower().replace(" ", "_")


def flatten_nested(namespace, summary):
    """{metric: {stat: val}} -> {'namespace.metric_slug.stat': val}."""
    out = {}
    for metric, stats in summary.items():
        slug = _slug(metric)
        for stat, val in stats.items():
            out[f"{namespace}.{slug}.{stat}"] = val
    return out


def prefix_flat(namespace, flat):
    """{'sub.stat': val} -> {'namespace.sub.stat': val}."""
    return {f"{namespace}.{key}": val for key, val in flat.items()}


# ============================================================
# 4. METRIC POLICY  (replace the missing evals.metric_registry)
# ============================================================
# A metric is "info" when it describes the distribution or is a secondary
# operational number. Everything else (pass rates, scores, SLO verdicts) is
# a gate/guardrail and is kept in the default snapshot.
try:
    from evals.metric_registry import rule_for
except ImportError:
    _INFO_STATS = {"n", "mean", "min", "max", "p50", "p99"}
    _INFO_IDS = {
        "ops.latency.e2e_mean_ms",
        "ops.latency.e2e_p50_ms",
        "ops.latency.e2e_p99_ms",
        "ops.latency.avg_answer_len",
        "ops.latency.retrieval_p95_ms",
        "ops.latency.generation_p95_ms",
        "ops.cost.cost_per_query_inr",
        "ops.cost.avg_input_tokens",
        "ops.cost.avg_output_tokens",
        "ops.cost.avg_cached_tokens",
        "ops.cost.output_cost_share_pct",
        "ops.cost.monthly_usd",
        "ops.reliability.total_requests",
    }

    def rule_for(metric_id):
        tail = metric_id.rsplit(".", 1)[-1]
        kind = "info" if (metric_id in _INFO_IDS or tail in _INFO_STATS) else "gate"
        return {"kind": kind}


# ============================================================
# 5. RUN METADATA  (provenance -- what produced these numbers)
# ============================================================
def _git_sha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _prompt_hash():
    # Hash the generator prompt so a silent prompt edit shows up as a new hash.
    try:
        from Src.rag_eval_project.generator import prompt
        return hashlib.sha256(str(prompt).encode()).hexdigest()[:12]
    except Exception:
        return "unknown"


def build_metadata(label):
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "prompt_hash": _prompt_hash(),
        "label": label,          # human note: what change this snapshot represents
        # TODO: once you have a central config, stamp model / top_k / embedding here
        #       so the baseline records exactly what pipeline it measured.
    }


# ============================================================
# 6. RUN ONE STANDALONE EVAL SCRIPT + CAPTURE ITS RESULTS
# ============================================================
def _summarize_evaluations(namespace, results):
    """Flatten captured deepeval EvaluationResult objects into dotted metrics."""
    buckets = {}
    for result in results:
        if result is None:
            continue
        for test_result in getattr(result, "test_results", None) or []:
            for metric in getattr(test_result, "metrics_data", None) or []:
                name = getattr(metric, "name", None) or "metric"
                bucket = buckets.setdefault(name, {"passes": [], "scores": []})
                score = getattr(metric, "score", None)
                if score is not None:
                    bucket["scores"].append(float(score))
                if getattr(metric, "error", None):
                    bucket["passes"].append(False)
                    continue
                success = getattr(metric, "success", None)
                if success is None and score is not None:
                    threshold = getattr(metric, "threshold", None)
                    if threshold is not None:
                        success = score >= threshold
                if success is not None:
                    bucket["passes"].append(bool(success))

    summary = {}
    for name, bucket in buckets.items():
        slug = _slug(name)
        if bucket["passes"]:
            summary[f"{namespace}.{slug}.n"] = len(bucket["passes"])
            summary[f"{namespace}.{slug}.pass_rate"] = (
                sum(bucket["passes"]) / len(bucket["passes"])
            )
        elif bucket["scores"]:
            summary[f"{namespace}.{slug}.n"] = len(bucket["scores"])
        if bucket["scores"]:
            summary[f"{namespace}.{slug}.avg_score"] = (
                sum(bucket["scores"]) / len(bucket["scores"])
            )
    return summary


def _run_script(namespace, filename, shared_retriever):
    """Execute one eval script, capturing every deepeval.evaluate() result."""
    path = EVALS_DIR / filename
    captured = []

    original_evaluate = deepeval.evaluate

    def capture_evaluate(*args, **kwargs):
        result = original_evaluate(*args, **kwargs)
        captured.append(result)
        return result

    # retriever_eval.py builds a fresh retriever; make it reuse the shared one
    # so the suite measures the same retriever the pipeline uses.
    import Src.rag_eval_project.retriever as retriever_module
    original_helper = retriever_module.retriever_helper

    deepeval.evaluate = capture_evaluate
    retriever_module.retriever_helper = lambda: shared_retriever
    try:
        runpy.run_path(str(path), run_name=f"evals._suite_{namespace}")
        ok, error = True, None
    except Exception as exc:
        ok, error = False, f"{type(exc).__name__}: {exc}"
        print(f"[{namespace}] FAILED: {error}")
    finally:
        deepeval.evaluate = original_evaluate
        retriever_module.retriever_helper = original_helper

    metrics = {f"{namespace}.run_ok": ok}
    if error is not None:
        metrics[f"{namespace}.error"] = error
    metrics.update(_summarize_evaluations(namespace, captured))
    return metrics


# ============================================================
# 7. THE SUITE
# ============================================================
def run_suite(label="", quiet=False, full=False):
    """Build one pipeline, run every eval against it, return a snapshot dict.

    By default the snapshot keeps only what drives a decision -- gates and
    guardrails (pass rates + headline operational numbers). Distribution
    stats (avg/min/max/n) and secondary operational numbers are 'info' and are
    written only with full=True. The rule in section 4 is the single source of
    truth: the same rule that decides the verdict decides what we persist.
    """
    verbose = not quiet
    t_start = time.perf_counter()

    # --- build ONCE, inject everywhere ---
    print("Building pipeline (once)...")
    rag = rag_pipeline
    shared_retriever = retriever

    metrics = {}
    total_steps = len(EVAL_SCRIPTS) + 1

    # --- QUALITY + SAFETY (standalone scripts) ---
    for step, (namespace, filename) in enumerate(EVAL_SCRIPTS, start=1):
        print(f"\n[{step}/{total_steps}] {namespace} eval ({filename})...")
        metrics.update(_run_script(namespace, filename, shared_retriever))

    # --- OPERATIONAL (accepts the shared pipeline) ---
    print(f"\n[{total_steps}/{total_steps}] operational evals...")
    metrics.update(prefix_flat("ops", ops_eval.run_ops(rag, verbose=verbose)))

    elapsed = time.perf_counter() - t_start

    # Trim to what matters unless --full.
    if not full:
        metrics = {mid: v for mid, v in metrics.items()
                   if rule_for(mid)["kind"] != "info"}

    snapshot = {
        "metadata": {
            **build_metadata(label),
            "suite_seconds": round(elapsed, 1),
            "full": full,
            "n_metrics": len(metrics),
        },
        "metrics": metrics,
    }
    return snapshot


# ============================================================
# 8. WRITE + REPORT
# ============================================================
def write_snapshot(snapshot, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(snapshot, f, indent=2, sort_keys=True)
    return path


def print_snapshot(snapshot):
    meta = snapshot["metadata"]
    metrics = snapshot["metrics"]
    print("\n" + "=" * 74)
    print("SNAPSHOT")
    print("=" * 74)
    print(f"label         : {meta.get('label') or '(none)'}")
    print(f"created_at    : {meta['created_at']}")
    print(f"git_sha       : {meta['git_sha']}    prompt_hash: {meta['prompt_hash']}")
    print(f"suite_seconds : {meta['suite_seconds']}s     metrics: {len(metrics)}")
    print("-" * 74)
    for key in sorted(metrics):
        val = metrics[key]
        shown = f"{val:.4f}" if isinstance(val, float) else str(val)
        print(f"  {key:<44} {shown}")
    print("=" * 74)


# ============================================================
# 9. ENTRYPOINT
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Run the full eval suite and write a snapshot.")
    parser.add_argument("--baseline", action="store_true",
                        help=f"write to {BASELINE_PATH} (bless this run as the baseline)")
    parser.add_argument("--out", default=None, help="custom output path")
    parser.add_argument("--label", default="", help="describe the change this snapshot represents")
    parser.add_argument("--quiet", action="store_true", help="suppress per-eval ops/safety chatter")
    parser.add_argument("--full", action="store_true",
                        help="also write info metrics (avg/min/max/n, secondary latency/cost)")
    args = parser.parse_args()

    out = args.out or (BASELINE_PATH if args.baseline else CANDIDATE_PATH)

    snapshot = run_suite(label=args.label, quiet=args.quiet, full=args.full)
    print_snapshot(snapshot)
    path = write_snapshot(snapshot, out)
    print(f"\nwrote snapshot -> {path}")


if __name__ == "__main__":
    main()
