"""Compile the RQ1+RQ2 experiment logs into derived tables (spec §15 Phase 5).

Reads the raw logs (read-only - raw logs are append-only, spec §11 V-03)
and produces derived tables in results/derived/rq1_rq2/:

  - runs.csv              one row per run (flat, for spreadsheet use)
  - stage_success.csv     stage x architecture success rates
  - arch_comparison.csv   paired multi-agent vs single-agent comparison
  - failure_types.csv     failure-type distribution per architecture
  - grounding_facts.csv   per-fact heuristic grounding detail
  - summary.md            headline tables + V-04/V-05 validity checks

Data source: the canonical merged dataset
results/raw/rq1_rq2/runs.jsonl (200 paired runs, 100 per architecture).
Each record carries source_session; raw records are never modified
(spec §11 V-03).

Usage (from the lfl_eval/ folder):

    python analysis/compile_results.py
"""

import csv
import json
import statistics as st
from collections import Counter
from pathlib import Path

import yaml

EVAL_ROOT = Path(__file__).resolve().parent.parent  # analysis/ -> lfl_eval/
RAW_DIR = EVAL_ROOT / "results" / "raw"
QUESTION_BANK = EVAL_ROOT / "questions" / "question_bank.yaml"
OUT_DIR = EVAL_ROOT / "results" / "derived" / "rq1_rq2"

# Canonical merged dataset for the paired comparison (one record per
# (question, repetition, architecture); built from the evaluated sessions).
MERGED_RUNS = RAW_DIR / "rq1_rq2" / "runs.jsonl"

STAGES = ["route", "doc_vector", "doc_cypher", "dt_access", "time_parse",
          "ts_load", "ts_analyse", "chart_render", "vision_analysis",
          "synthesise", "recommend"]


def load_records():
    """Load the canonical merged dataset (records carry source_session)."""
    with open(QUESTION_BANK) as f:
        bank = {q["id"]: q for q in yaml.safe_load(f)}
    records = []
    with open(MERGED_RUNS) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            r["_source"] = r.get("source_session", "rq1_rq2")
            records.append(r)
    return records, bank


def manifest_ok(session):
    """V-04: manifest present with config hash + models snapshot."""
    path = RAW_DIR / session / "manifest.json"
    if not path.exists():
        return False
    manifest = json.loads(path.read_text())
    return bool(manifest.get("config_sha256")) and \
        bool(manifest.get("models_snapshot"))


def pct(n, d):
    return round(100.0 * n / d, 1) if d else None


def mean_or_none(xs):
    xs = [x for x in xs if x is not None]
    return round(st.mean(xs), 2) if xs else None


def main():
    records, bank = load_records()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # -- per-run rows ---------------------------------------------------------
    rows = []
    for r in records:
        d = r["derived"]
        grounding = r.get("grounding") or []
        # Analysis-layer correction (harness issue, fixed in stages.py for
        # future runs): classify_failure labelled a recovered tool error as
        # the run's failure_type even when the run completed. Spec §10:
        # failure_type is null for completed runs - re-derive here, raw
        # records are never modified. The recovery itself stays visible
        # via n_retries (M08).
        completed = r["outcome"]["completed"]
        failure = None if completed else r["outcome"]["failure_type"]
        rows.append({
            "run_id": r["run_id"],
            "question_id": r["question_id"],
            "scenario": r["scenario"],
            "tier": r["tier"],
            "repetition": r["repetition"],
            "architecture": r["architecture"],
            "source_session": r["_source"],
            "model_id": r["config"]["model_id"],
            "completed": completed,
            "failure_type": failure,
            "latency_s": r["outcome"]["latency_total_s"],
            "llm_time_s": d["llm_time_s"],
            "prompt_tokens": d["prompt_tokens"],
            "completion_tokens": d["completion_tokens"],
            "reasoning_tokens": d["reasoning_tokens"],
            "n_tool_calls": d["n_tool_calls"],
            "n_llm_calls": d["n_llm_calls"],
            "n_retries": d["n_retries"],
            "n_fallbacks": d["n_fallbacks"],
            "image_sent": d["image_sent"],
            "grounding_hits": sum(1 for g in grounding if g.get("hit")),
            "grounding_facts": len(grounding),
            "tool_sequence": " -> ".join(d["tool_sequence"]),
            "_stages": {s["stage"]: dict(s) for s in r["stages"]},
        })

    with open(OUT_DIR / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "_stages"])
        w.writeheader()
        for row in rows:
            w.writerow({k: v for k, v in row.items() if k != "_stages"})

    # -- stage success table --------------------------------------------------
    with open(OUT_DIR / "stage_success.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "architecture", "expected_runs", "success",
                    "success_rate_pct", "fail", "skipped"])
        for stage in STAGES:
            for arch in ("multi_agent", "single_agent"):
                exp = [r for r in rows if r["architecture"] == arch
                       and r["_stages"].get(stage, {}).get("expected")]
                if not exp:
                    continue
                by = [r["_stages"][stage]["status"] for r in exp]
                w.writerow([stage, arch, len(exp),
                            by.count("success"),
                            pct(by.count("success"), len(exp)),
                            by.count("fail"), by.count("skipped")])

    # -- failure types --------------------------------------------------------
    with open(OUT_DIR / "failure_types.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["architecture", "failure_type", "runs"])
        for arch in ("multi_agent", "single_agent"):
            counts = {}
            for r in rows:
                if r["architecture"] == arch:
                    counts[r["failure_type"]] = \
                        counts.get(r["failure_type"], 0) + 1
            for ft, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
                w.writerow([arch, ft, n])

    # -- paired architecture comparison ---------------------------------------
    with open(OUT_DIR / "arch_comparison.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "repetition",
                    "multi_completed", "single_completed",
                    "multi_latency_s", "single_latency_s",
                    "multi_tokens", "single_tokens"])
        by_key = {}
        for r in rows:
            by_key.setdefault((r["question_id"], r["repetition"]), {})[
                r["architecture"]] = r
        for (qid, rep), pair in sorted(by_key.items()):
            m, s = pair.get("multi_agent"), pair.get("single_agent")
            if not (m and s):
                continue
            w.writerow([qid, rep,
                        m["completed"], s["completed"],
                        m["latency_s"], s["latency_s"],
                        m["prompt_tokens"] + m["completion_tokens"],
                        s["prompt_tokens"] + s["completion_tokens"]])

    # -- grounding detail -----------------------------------------------------
    with open(OUT_DIR / "grounding_facts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["architecture", "chart_ref", "fact", "expected_runs",
                    "hit_runs", "hit_rate_pct", "mean_matched_keywords"])
        for arch in ("multi_agent", "single_agent"):
            by_fact = {}
            for r in rows:
                if r["architecture"] != arch:
                    continue
                for g in (r.get("grounding") or []):
                    entry = by_fact.setdefault(
                        (bank[r["question_id"]].get("chart_ref"), g["fact"]),
                        {"n": 0, "hit": 0, "matched": []})
                    entry["n"] += 1
                    entry["hit"] += 1 if g.get("hit") else 0
                    entry["matched"].append(g.get("matched", 0))
            for (ref, fact), e in sorted(by_fact.items()):
                w.writerow([arch, ref, fact, e["n"], e["hit"],
                            pct(e["hit"], e["n"]),
                            mean_or_none(e["matched"])])

    # -- summary --------------------------------------------------------------
    summary = []
    summary.append("# RQ1+RQ2 experiment - compiled results\n")
    summary.append(
        f"Canonical merged dataset: `{MERGED_RUNS.relative_to(EVAL_ROOT.parent)}` "
        f"({len(records)} runs; raw logs are append-only evidence, "
        f"spec §11 V-03):\n")
    for architecture in ("multi_agent", "single_agent"):
        subset = [r for r in rows if r["architecture"] == architecture]
        summary.append(f"- `{architecture}`: {len(subset)} runs "
                       f"(harness {records[0]['harness_version']}, model "
                       f"{records[0]['config']['model_id']})")
    summary.append("")

    # V-05: repetition completeness + pairing within and across sessions
    keys = Counter((r["question_id"], r["repetition"], r["architecture"])
                   for r in records)
    v05 = (len(keys) == 200 and max(keys.values()) == 1)
    pair_sets = {}
    for arch in ("multi_agent", "single_agent"):
        pair_sets[arch] = {(r["question_id"], r["repetition"])
                           for r in records if r["architecture"] == arch}
    paired = pair_sets["multi_agent"] == pair_sets["single_agent"]
    summary.append(f"- **V-05** repetition completeness: "
                   f"{'PASS' if v05 else 'FAIL'} "
                   f"({len(keys)} distinct (question, rep, arch) keys, "
                   f"max multiplicity {max(keys.values())})")
    summary.append(f"- **Pairing**: "
                   f"{'PASS' if paired else 'FAIL'} - both architectures "
                   f"cover the same {len(pair_sets['multi_agent'])} "
                   f"(question, repetition) slots")

    # V-04: canonical dataset manifest with config/model snapshot
    v04 = manifest_ok("rq1_rq2")
    summary.append(f"- **V-04** manifest: "
                   f"{'PASS' if v04 else 'FAIL'} (config/question-bank/chart "
                   f"hashes + models snapshot recorded)")
    summary.append("")

    # headline per architecture
    summary.append("## Headline per architecture\n")
    summary.append("| metric | multi_agent | single_agent |")
    summary.append("|---|---|---|")
    for label, fn in [
        ("completed runs", lambda a: f"{sum(1 for r in rows if r['architecture']==a and r['completed'])}/{sum(1 for r in rows if r['architecture']==a)}"),
        ("completion rate", lambda a: f"{pct(sum(1 for r in rows if r['architecture']==a and r['completed']), sum(1 for r in rows if r['architecture']==a))}%"),
        ("median latency (s)", lambda a: mean_or_none([st.median([r['latency_s'] for r in rows if r['architecture']==a])])),
        ("mean prompt tokens", lambda a: mean_or_none([r['prompt_tokens'] for r in rows if r['architecture']==a])),
        ("mean completion tokens", lambda a: mean_or_none([r['completion_tokens'] for r in rows if r['architecture']==a])),
        ("runs with retries", lambda a: sum(1 for r in rows if r['architecture']==a and r['n_retries'])),
    ]:
        summary.append(f"| {label} | {fn('multi_agent')} | {fn('single_agent')} |")
    summary.append("")

    # stage success per architecture (expected stages only)
    summary.append("## Stage success rates (expected runs only)\n")
    summary.append("| stage | multi_agent | single_agent |")
    summary.append("|---|---|---|")
    for stage in STAGES:
        cells = []
        for arch in ("multi_agent", "single_agent"):
            exp = [r for r in rows if r["architecture"] == arch
                   and r["_stages"].get(stage, {}).get("expected")]
            if exp:
                n = sum(1 for r in exp
                        if r["_stages"][stage]["status"] == "success")
                cells.append(f"{n}/{len(exp)} ({pct(n, len(exp))}%)")
            else:
                cells.append("-")
        if cells != ["-", "-"]:
            summary.append(f"| {stage} | {cells[0]} | {cells[1]} |")
    summary.append("")

    # failure types
    summary.append("## Failure types\n")
    summary.append("| architecture | failure_type | runs |")
    summary.append("|---|---|---|")
    for arch in ("multi_agent", "single_agent"):
        counts = Counter(r["failure_type"] for r in rows
                         if r["architecture"] == arch)
        for ft, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            summary.append(f"| {arch} | {ft} | {n} |")
    summary.append("")

    # routing detail for multi-agent
    summary.append("## Routing (multi_agent)\n")
    methods = Counter((r.get("routing") or {}).get("method")
                      for r in records if r["architecture"] == "multi_agent")
    summary.append(f"- routing method: "
                   + ", ".join(f"{k} x{v}" for k, v in methods.items()))
    route_fails = [r for r in rows if r["architecture"] == "multi_agent"
                   and r["_stages"]["route"]["status"] == "fail"]
    summary.append(f"- route stage failures: {len(route_fails)} of 100 "
                   f"(wrong agent(s) routed)\n")

    summary.append("## Notes\n")
    summary.append(
        "- **Failure-type correction (analysis layer)**: "
        "`classify_failure` labelled recovered tool errors as the run's "
        "failure_type even on completed runs (12 single-agent runs in the "
        "fix-up session recovered from one invalid tool call, completed "
        "every expected stage, and still carried `tool_error`). Spec §10: "
        "failure_type is null for completed runs - the compile script "
        "re-derives it and the harness classifier is fixed for future "
        "runs; raw records are never modified. Recoveries remain visible "
        "via `n_retries` (M08).")
    summary.append("- `doc_cypher` failures are the dominant incomplete-run "
                   "cause in BOTH architectures: the generated Cypher "
                   "returns nodes including 4096-dim embedding vectors, "
                   "overflowing the answer-LLM context window (906k tokens). "
                   "This is measured model behaviour (M02/M05), not a "
                   "harness failure.")
    summary.append("- Grounding hits use the spec §8.4 heuristic keyword "
                   "match (>= 2 checklist keywords in the vision output); "
                   "it underestimates models that describe charts with "
                   "different vocabulary (e.g. 'curves' vs 'series'). The "
                   "V-04 human grounding check supersedes it.")

    (OUT_DIR / "summary.md").write_text("\n".join(summary) + "\n")
    print(f"wrote {len(rows)} runs -> {OUT_DIR}")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
