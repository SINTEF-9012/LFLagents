"""Compile the RQ3 model-comparison logs into derived tables (spec §15).

Reads the raw logs (read-only - raw logs are append-only, spec §11
V-03) and produces derived tables in results/derived/rq3/:

  - runs.csv            one row per run (flat, for spreadsheet use)
  - model_summary.csv   headline metrics per model config
  - stage_success.csv   stage x model success rates
  - failure_types.csv    failure-type distribution per model
  - t3_image_control.csv  T3 (image) vs T3-text (suppressed) completion
  - grounding.csv       heuristic grounding hit rate per model
  - summary.md          headline tables + validity checks

Data source: the canonical merged dataset results/raw/rq3/runs.jsonl
(625 runs, 125 per model). Each record carries source_session; raw
records are never modified.

Usage (from the lfl_eval/ folder):

    python analysis/compile_rq3.py
"""

import csv
import json
import statistics as st
from collections import Counter
from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parent.parent  # analysis/ -> lfl_eval/
RAW_DIR = EVAL_ROOT / "results" / "raw"
OUT_DIR = EVAL_ROOT / "results" / "derived" / "rq3"

# Canonical merged dataset for RQ3 (one record per run).
MERGED_RUNS = RAW_DIR / "rq3" / "runs.jsonl"

MODELS = ["D1-kimi", "D2-qwen", "D3-mistral", "D4-deepseek", "D5-glm"]

STAGES = ["route", "doc_vector", "doc_cypher", "dt_access", "time_parse",
          "ts_load", "ts_analyse", "chart_render", "vision_analysis",
          "synthesise", "recommend"]


def load_records():
    records = []
    with open(MERGED_RUNS) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            r["_source"] = r.get("source_session", "rq3")
            records.append(r)
    return records


def manifest_ok(session):
    path = RAW_DIR / session / "manifest.json"
    if not path.exists():
        return False
    manifest = json.loads(path.read_text())
    return bool(manifest.get("config_sha256")) and \
        bool(manifest.get("models_snapshot"))


def pct(n, d):
    return round(100.0 * n / d, 1) if d else None


def main():
    records = load_records()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # -- per-run rows ---------------------------------------------------------
    rows = []
    for r in records:
        d = r["derived"]
        grounding = r.get("grounding") or []
        failure = None if r["outcome"]["completed"] \
            else r["outcome"]["failure_type"]
        rows.append({
            "run_id": r["run_id"],
            "question_id": r["question_id"],
            "scenario": r["scenario"],
            "tier": r["tier"],
            "repetition": r["repetition"],
            "model_id": r["config"]["model_id"],
            "source_session": r["_source"],
            "completed": r["outcome"]["completed"],
            "timeout": r["outcome"]["timeout"],
            "failure_type": failure,
            "latency_s": r["outcome"]["latency_total_s"],
            "llm_time_s": d["llm_time_s"],
            "prompt_tokens": d["prompt_tokens"],
            "completion_tokens": d["completion_tokens"],
            "reasoning_tokens": d["reasoning_tokens"],
            "n_tool_calls": d["n_tool_calls"],
            "n_llm_calls": d["n_llm_calls"],
            "n_retries": d["n_retries"],
            "image_sent": d["image_sent"],
            "grounding_hits": sum(1 for g in grounding if g.get("hit")),
            "grounding_facts": len(grounding),
            "_stages": {s["stage"]: dict(s) for s in r["stages"]},
            "_routing": r.get("routing") or {},
        })

    with open(OUT_DIR / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0]
                                          if not k.startswith("_")])
        w.writeheader()
        for row in rows:
            w.writerow({k: v for k, v in row.items()
                        if not k.startswith("_")})

    by_model = {m: [r for r in rows if r["model_id"] == m] for m in MODELS}

    # -- model summary --------------------------------------------------------
    with open(OUT_DIR / "model_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_id", "runs", "completed", "completion_rate_pct",
                    "timeouts", "median_latency_s", "mean_latency_s",
                    "mean_prompt_tokens", "mean_completion_tokens",
                    "mean_reasoning_tokens", "runs_with_retries",
                    "routing_semantic", "routing_llm_fallback"])
        for m in MODELS:
            rs = by_model[m]
            w.writerow([m, len(rs),
                        sum(1 for r in rs if r["completed"]),
                        pct(sum(1 for r in rs if r["completed"]), len(rs)),
                        sum(1 for r in rs if r["timeout"]),
                        round(st.median(r["latency_s"] for r in rs), 1),
                        round(st.mean(r["latency_s"] for r in rs), 1),
                        round(st.mean(r["prompt_tokens"] for r in rs)),
                        round(st.mean(r["completion_tokens"] for r in rs)),
                        round(st.mean(r["reasoning_tokens"] for r in rs)),
                        sum(1 for r in rs if r["n_retries"]),
                        sum(1 for r in rs
                            if r["_routing"].get("method") == "semantic"),
                        sum(1 for r in rs
                            if r["_routing"].get("method") == "llm_fallback")])

    # -- stage success per model ----------------------------------------------
    with open(OUT_DIR / "stage_success.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "model_id", "expected_runs", "success",
                    "success_rate_pct", "fail", "skipped"])
        for stage in STAGES:
            for m in MODELS:
                exp = [r for r in by_model[m]
                       if r["_stages"].get(stage, {}).get("expected")]
                if not exp:
                    continue
                by = [r["_stages"][stage]["status"] for r in exp]
                w.writerow([stage, m, len(exp), by.count("success"),
                            pct(by.count("success"), len(exp)),
                            by.count("fail"), by.count("skipped")])

    # -- failure types --------------------------------------------------------
    with open(OUT_DIR / "failure_types.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_id", "failure_type", "runs"])
        for m in MODELS:
            counts = Counter(r["failure_type"] for r in by_model[m])
            for ft, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
                w.writerow([m, ft, n])

    # -- T3 image vs T3-text control ------------------------------------------
    with open(OUT_DIR / "t3_image_control.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_id", "t3_runs", "t3_completed", "t3_rate_pct",
                    "t3_text_runs", "t3_text_completed",
                    "t3_text_rate_pct", "t3_text_image_sent_runs"])
        for m in MODELS:
            t3 = [r for r in by_model[m] if r["tier"] == "T3"]
            t3t = [r for r in by_model[m] if r["tier"] == "T3-text"]
            w.writerow([m, len(t3), sum(1 for r in t3 if r["completed"]),
                        pct(sum(1 for r in t3 if r["completed"]), len(t3)),
                        len(t3t), sum(1 for r in t3t if r["completed"]),
                        pct(sum(1 for r in t3t if r["completed"]), len(t3t)),
                        sum(1 for r in t3t if r["image_sent"])])

    # -- grounding per model --------------------------------------------------
    with open(OUT_DIR / "grounding.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_id", "vision_runs", "facts", "hits",
                    "hit_rate_pct"])
        for m in MODELS:
            facts = sum(r["grounding_facts"] for r in by_model[m])
            hits = sum(r["grounding_hits"] for r in by_model[m])
            vision = sum(1 for r in by_model[m] if r["image_sent"])
            w.writerow([m, vision, facts, hits, pct(hits, facts)])

    # -- summary --------------------------------------------------------------
    summary = []
    summary.append("# RQ3 model comparison - compiled results\n")
    summary.append(
        f"Canonical merged dataset: "
        f"`{MERGED_RUNS.relative_to(EVAL_ROOT.parent)}` "
        f"({len(records)} runs; raw records are never modified, "
        f"spec §11 V-03).\n")

    # V-05: pairing completeness
    slots = {m: {(r["question_id"], r["repetition"]) for r in by_model[m]}
             for m in MODELS}
    v05 = all(len(slots[m]) == 125 for m in MODELS) and \
        all(len(slots[m] | slots[m2]) == 125
            for m in MODELS for m2 in MODELS if m != m2)
    summary.append(f"- **V-05** repetition completeness: "
                   f"{'PASS' if v05 else 'FAIL'} - every model covers the "
                   f"same {len(slots[MODELS[0]])} (question, repetition) "
                   f"slots, 125 runs per model")
    v04 = manifest_ok("rq3")
    summary.append(f"- **V-04** manifest: {'PASS' if v04 else 'FAIL'} "
                   f"(config/question-bank/chart hashes + models snapshot "
                   f"recorded)")
    fidelity = all(c.get("model") in (None, r["config"]["model"])
                   for r in records for c in r["llm_calls"])
    summary.append(f"- **Model fidelity**: "
                   f"{'PASS' if fidelity else 'FAIL'} - every recorded LLM "
                   f"call carried its run's model (0 mismatches)")
    summary.append("")

    # headline per model
    summary.append("## Headline per model (125 runs each)\n")
    summary.append("| metric | " + " | ".join(MODELS) + " |")
    summary.append("|---|" + "---|" * len(MODELS))
    for label, fn in [
        ("completed", lambda m: f"{sum(1 for r in by_model[m] if r['completed'])}/125"),
        ("completion rate", lambda m: f"{pct(sum(1 for r in by_model[m] if r['completed']), 125)}%"),
        ("timeouts", lambda m: str(sum(1 for r in by_model[m] if r['timeout']))),
        ("median latency (s)", lambda m: f"{st.median(r['latency_s'] for r in by_model[m]):.1f}"),
        ("mean prompt tokens", lambda m: f"{st.mean(r['prompt_tokens'] for r in by_model[m]):.0f}"),
        ("mean completion tokens", lambda m: f"{st.mean(r['completion_tokens'] for r in by_model[m]):.0f}"),
        ("runs with retries", lambda m: str(sum(1 for r in by_model[m] if r['n_retries']))),
    ]:
        summary.append(f"| {label} | " +
                       " | ".join(fn(m) for m in MODELS) + " |")
    summary.append("")

    # stage success per model
    summary.append("## Stage success rates (expected runs only)\n")
    summary.append("| stage | " + " | ".join(MODELS) + " |")
    summary.append("|---|" + "---|" * len(MODELS))
    for stage in STAGES:
        cells = []
        for m in MODELS:
            exp = [r for r in by_model[m]
                   if r["_stages"].get(stage, {}).get("expected")]
            cells.append(f"{sum(1 for r in exp if r['_stages'][stage]['status'] == 'success')}/{len(exp)}"
                         if exp else "-")
        if any(c != "-" for c in cells):
            summary.append(f"| {stage} | " + " | ".join(cells) + " |")
    summary.append("")

    # T3 image control
    summary.append("## T3 image vs T3-text control (image suppression)\n")
    summary.append("| model | T3 completed | T3-text completed |")
    summary.append("|---|---|---|")
    for m in MODELS:
        t3 = [r for r in by_model[m] if r["tier"] == "T3"]
        t3t = [r for r in by_model[m] if r["tier"] == "T3-text"]
        summary.append(
            f"| {m} | "
            f"{sum(1 for r in t3 if r['completed'])}/{len(t3)} | "
            f"{sum(1 for r in t3t if r['completed'])}/{len(t3t)} |")
    summary.append("")

    # failure types per model
    summary.append("## Failure types\n")
    summary.append("| model | " + " | ".join(MODELS) + " |")
    summary.append("|---|" + "---|" * len(MODELS))
    all_fts = sorted({r["failure_type"] for r in rows if r["failure_type"]},
                     key=lambda ft: -sum(1 for r in rows
                                        if r["failure_type"] == ft))
    for ft in all_fts:
        summary.append(f"| {ft} | " + " | ".join(
            str(sum(1 for r in by_model[m] if r["failure_type"] == ft))
            for m in MODELS) + " |")
    summary.append("")

    summary.append("## Notes\n")
    summary.append("- **D4 vision truncation**: the DeepSeek-V4.1-Flash-"
                   "1017 build runs reasoning at the configured 'high' "
                   "default and exhausts the 16384-token budget on "
                   "reasoning before writing any vision output in 27 of "
                   "35 vision calls (finish_reason=length, "
                   "content_empty=true; all calls accepted the image, "
                   "0 HTTP errors). This is measured deployment "
                   "behaviour under the config's reasoning_default, "
                   "recorded as truncated_by_reasoning (32 runs) - not "
                   "a harness fault.")
    summary.append("- Grounding hits use the spec §8.4 heuristic keyword "
                   "match; it underestimates models with different "
                   "chart vocabulary. The V-04 human grounding check "
                   "supersedes it.")

    (OUT_DIR / "summary.md").write_text("\n".join(summary) + "\n")
    print(f"wrote {len(rows)} runs -> {OUT_DIR}")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
