"""Summarize the Phase-3 pilot log (spec §12 Phase 3).

Reads results/raw/pilot/runs.jsonl (read-only — raw logs are append-only,
spec §11 V-03) and produces derived summaries in results/derived/pilot/:

  - pilot_summary.csv   one row per (scenario group, architecture)
  - pilot_summary.md    human-readable tables + validation checks
  - pilot_runs.csv      one row per run (flat, for quick spreadsheet use)

The pilot log is the simplified one written by run_pilot.py: it carries
latency, status and a response excerpt per run — not the full stage /
routing / token instrumentation. The checks below therefore cover what
this log can actually support; the remaining Phase-3 acceptance checks
(routing >= 4/5, stage success, token counts) need the full harness runs.

Usage (from the lfl_eval/ folder):

    python analysis/pilot_summary.py
"""

import csv
import json
import statistics as st
from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parent.parent  # analysis/ -> lfl_eval/
RUNS_PATH = EVAL_ROOT / "results" / "raw" / "pilot" / "runs.jsonl"
OUT_DIR = EVAL_ROOT / "results" / "derived" / "pilot"

REQUIRED_KEYS = [
    "run_id", "timestamp_start", "question_id", "architecture",
    "model", "status", "latency_s", "response_excerpt",
]
TIMEOUT_S = 300  # spec §3: run timeout


def group_of(question_id: str) -> str:
    """Question id -> scenario group (S1, S2, S3, S3-text, S5, S6)."""
    if question_id.endswith("-text"):
        return "S3-text"
    return question_id.split("-")[0]


def load_runs() -> list:
    """Load the JSONL log read-only and validate its schema."""
    records = []
    with open(RUNS_PATH) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"line {lineno}: invalid JSON ({e})")
            missing = [k for k in REQUIRED_KEYS if k not in rec]
            if missing:
                raise SystemExit(f"line {lineno}: missing keys {missing}")
            records.append(rec)
    if not records:
        raise SystemExit(f"no records found in {RUNS_PATH}")
    return records


def check_completeness(records) -> list:
    """Phase-3 style sanity checks; returns a list of (check, ok, detail)."""
    checks = []

    n_multi = sum(1 for r in records if r["architecture"] == "multi_agent")
    n_single = sum(1 for r in records if r["architecture"] == "single_agent")
    checks.append((
        "both architectures present",
        n_multi > 0 and n_single > 0,
        f"multi_agent={n_multi}, single_agent={n_single}",
    ))

    # Every question id must appear under both architectures
    by_q = {}
    for r in records:
        by_q.setdefault(r["question_id"], set()).add(r["architecture"])
    incomplete = sorted(q for q, archs in by_q.items() if archs != {"multi_agent", "single_agent"})
    checks.append((
        "every question ran under both architectures",
        not incomplete,
        f"{len(by_q)} questions" + (f", incomplete: {incomplete}" if incomplete else ""),
    ))

    # No nulls where data should exist (spec §12: stage checks produce no null)
    nulls = [r["question_id"] for r in records
             if r["latency_s"] is None or r["status"] is None]
    checks.append(("no null latency/status", not nulls, str(nulls or "none")))

    # No run hit the timeout
    slow = [(r["question_id"], r["architecture"], r["latency_s"])
            for r in records if r["latency_s"] and r["latency_s"] > TIMEOUT_S]
    checks.append((
        f"no run exceeded {TIMEOUT_S}s timeout",
        not slow, str(slow or "none"),
    ))

    # Success rate
    n_ok = sum(1 for r in records if r["status"] == "success")
    checks.append((
        "all runs succeeded",
        n_ok == len(records),
        f"{n_ok}/{len(records)} success",
    ))
    return checks


def summarize(records) -> list:
    """One summary row per (group, architecture)."""
    groups = {}
    for r in records:
        groups.setdefault((group_of(r["question_id"]), r["architecture"]), []).append(r)

    rows = []
    for (grp, arch), runs in sorted(groups.items()):
        lat = sorted(r["latency_s"] for r in runs)
        n = len(lat)
        median = st.median(lat)
        q1 = st.quantiles(lat, n=4)[0] if n >= 4 else min(lat)
        q3 = st.quantiles(lat, n=4)[2] if n >= 4 else max(lat)
        p95 = lat[min(n - 1, max(0, round(0.95 * n) - 1))]
        rows.append({
            "group": grp,
            "architecture": arch,
            "runs": n,
            "success_rate": round(sum(1 for r in runs if r["status"] == "success") / n, 3),
            "latency_median_s": round(median, 2),
            "latency_iqr_s": round(q3 - q1, 2),
            "latency_mean_s": round(st.mean(lat), 2),
            "latency_p95_s": round(p95, 2),
            "latency_min_s": round(min(lat), 2),
            "latency_max_s": round(max(lat), 2),
        })
    return rows


def paired_diffs(records) -> list:
    """Per-question paired latency difference (multi_agent - single_agent)."""
    by_q = {}
    for r in records:
        by_q.setdefault(r["question_id"], {})[r["architecture"]] = r["latency_s"]
    rows = []
    for qid in sorted(by_q):
        pair = by_q[qid]
        if "multi_agent" in pair and "single_agent" in pair:
            rows.append({
                "question_id": qid,
                "group": group_of(qid),
                "multi_latency_s": pair["multi_agent"],
                "single_latency_s": pair["single_agent"],
                "diff_s": round(pair["multi_agent"] - pair["single_agent"], 2),
            })
    return rows


def image_overhead(records) -> list:
    """T3 vs T3-text per-question latency overhead (multi-agent only).

    Cheap stand-in for spec metric V3: S3-Qxx-text runs suppress the chart
    image, so (S3 latency - S3-text latency) approximates the image overhead.
    """
    multi = {}
    for r in records:
        if r["architecture"] != "multi_agent":
            continue
        base = r["question_id"].removesuffix("-text")
        multi.setdefault(base, {})[r["question_id"]] = r["latency_s"]
    rows = []
    for base, pair in sorted(multi.items()):
        if len(pair) == 2:  # both S3-Qxx and S3-Qxx-text present
            rows.append({
                "question_id": base,
                "with_image_s": pair[base],
                "text_only_s": pair[base + "-text"],
                "image_overhead_s": round(pair[base] - pair[base + "-text"], 2),
            })
    return rows


def write_outputs(rows, diffs, overhead, checks) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Flat per-run table for spreadsheet use
    with open(OUT_DIR / "pilot_runs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REQUIRED_KEYS + ["group"])
        writer.writeheader()
        for r in records:
            out = {k: r[k] for k in REQUIRED_KEYS}
            out["group"] = group_of(r["question_id"])
            writer.writerow(out)

    # Per (group, architecture) summary
    cols = list(rows[0].keys())
    with open(OUT_DIR / "pilot_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)

    # Paired multi-vs-single differences
    with open(OUT_DIR / "pilot_paired_diff.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(diffs[0].keys()))
        writer.writeheader()
        writer.writerows(diffs)

    # Image overhead (T3 vs T3-text)
    with open(OUT_DIR / "pilot_image_overhead.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(overhead[0].keys()))
        writer.writeheader()
        writer.writerows(overhead)

    # Human-readable report
    def md_table(data, cols):
        lines = ["| " + " | ".join(cols) + " |",
                 "|" + "|".join("---" for _ in cols) + "|"]
        for row in data:
            lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
        return "\n".join(lines)

    with open(OUT_DIR / "pilot_summary.md", "w") as f:
        f.write("# Phase-3 pilot summary\n\n")
        f.write(f"Source: `{RUNS_PATH.relative_to(EVAL_ROOT.parent)}` "
                f"({len(records)} runs, read-only)\n\n")
        f.write("## Validation checks\n\n")
        for name, ok, detail in checks:
            f.write(f"- {'PASS' if ok else 'FAIL'} — {name} ({detail})\n")
        f.write("\n## Latency per scenario group and architecture\n\n")
        f.write(md_table(rows, cols) + "\n")
        f.write("\n## Paired latency difference (multi − single), per question\n\n")
        f.write(md_table(diffs, list(diffs[0].keys())) + "\n")
        if overhead:
            f.write("\n## Image overhead (T3 vs T3-text, multi-agent)\n\n")
            f.write(md_table(overhead, list(overhead[0].keys())) + "\n")


if __name__ == "__main__":
    records = load_runs()
    checks = check_completeness(records)
    rows = summarize(records)
    diffs = paired_diffs(records)
    overhead = image_overhead(records)

    print(f"Loaded {len(records)} runs from {RUNS_PATH.relative_to(EVAL_ROOT.parent)}\n")
    print("Validation checks")
    for name, ok, detail in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name} ({detail})")

    print("\nLatency per (group, architecture)")
    hdr = f"{'group':<8}{'arch':<13}{'n':>3}{'ok%':>6}{'median':>8}{'IQR':>7}{'mean':>7}{'max':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['group']:<8}{r['architecture']:<13}{r['runs']:>3}"
              f"{r['success_rate'] * 100:>5.0f}%{r['latency_median_s']:>8.1f}"
              f"{r['latency_iqr_s']:>7.1f}{r['latency_mean_s']:>7.1f}"
              f"{r['latency_max_s']:>7.1f}")

    if diffs:
        med = st.median(d["diff_s"] for d in diffs)
        print(f"\nPaired latency diff (multi - single), n={len(diffs)}: "
              f"median {med:+.1f}s")

    if overhead:
        med = st.median(o["image_overhead_s"] for o in overhead)
        print(f"Image overhead (T3 - T3-text), n={len(overhead)}: "
              f"median {med:+.1f}s")

    write_outputs(rows, diffs, overhead, checks)
    print(f"\nWrote summaries to {OUT_DIR.relative_to(EVAL_ROOT.parent)}/")
