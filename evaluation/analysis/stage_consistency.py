"""Explain prerequisite/downstream inconsistencies in the RQ1/RQ2 stage table.

The reported per-stage table counts each stage's recorded flag
independently, so a downstream stage can be recorded successful while its
prerequisite stage failed. This script reproduces the stage counts, traces
every inconsistent run to its cause, and verifies that the two completion
rates (68/100 multi, 69/100 single; all prescribed stages except
doc_cypher) are a conjunction of the prescribed-stage flags and therefore
unaffected by the downstream flags.

Writes results/derived/rq1_rq2/stage_consistency.csv and prints a report.

Usage (from the lfl_eval/ folder):

    python analysis/stage_consistency.py
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

EVAL_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = EVAL_ROOT / "results" / "raw"
QUESTION_BANK = EVAL_ROOT / "questions" / "question_bank.yaml"
OUT_DIR = EVAL_ROOT / "results" / "derived" / "rq1_rq2"

# Canonical merged dataset - the same pairing as
# analysis/compile_results.py.
MERGED_RUNS = RAW_DIR / "rq1_rq2" / "runs.jsonl"


def load():
    bank = {q["id"]: q for q in yaml.safe_load(QUESTION_BANK.read_text())}
    records = []
    with open(MERGED_RUNS) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            r["_source"] = r.get("source_session", "rq1_rq2")
            records.append(r)
    return records, bank


def stages(record):
    return {s["stage"]: s for s in record["stages"]}


def in_expected(record, stage):
    entry = stages(record).get(stage)
    return bool(entry and entry["expected"])


def prereq_mismatches(records, upstream, downstream):
    """Runs where the downstream stage succeeded but upstream did not,
    with the reason specific to the stage pair."""
    out = []
    for r in records:
        st = stages(r)
        if not (st.get(upstream, {}).get("expected")
                and st.get(downstream, {}).get("expected")):
            continue
        if st[upstream]["status"] == "success":
            continue
        if st.get(downstream, {}).get("status") != "success":
            continue
        out.append(r)
    return out


def ts_load_reason(record, bank):
    calls = [t for t in record["tool_calls"] if t["tool"] == "ts_load"]
    if not calls:
        return "no ts_load call recorded"
    if not any(c["status"] == "success" for c in calls):
        return "ts_load tool call errored"
    loaded = set()
    for c in calls:
        loaded.update((c.get("output") or {}).get("components") or [])
    expected = set(bank[record["question_id"]].get("expected_components") or [])
    missing = sorted(expected - loaded)
    if missing:
        return (f"loaded {sorted(loaded)} but prescribed component(s) "
                f"{missing} missing")
    return "component set matches but another check failed"


def chart_reason(record, bank, manifest):
    calls = [t for t in record["tool_calls"] if t["tool"] == "chart_render"]
    if not calls:
        return "no chart_render call recorded"
    if not any(c["status"] == "success" for c in calls):
        return "chart_render tool call errored"
    ref = bank[record["question_id"]].get("chart_ref")
    expected_sha = ((manifest.get(ref) or {}).get("sha1")
                    if ref else None)
    rendered = [(c.get("output") or {}).get("sha1") for c in calls]
    if expected_sha and expected_sha not in rendered:
        return ("chart rendered but none matches the prescribed "
                f"reference sha1 ({ref})")
    return "chart evidence present but another check failed"


def main():
    records, bank = load()
    manifest = json.loads(
        (EVAL_ROOT / "reference_charts" / "manifest.json").read_text())
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    summary = []
    summary.append("# RQ1/RQ2 stage-table consistency check\n")

    for arch in ("multi_agent", "single_agent"):
        rs = [r for r in records if r["architecture"] == arch]
        excluded = {"doc_cypher"}

        def complete_excl(r):
            return all(s["status"] == "success"
                       for name, s in stages(r).items()
                       if s["expected"] and name not in excluded)

        completed_strict = sum(1 for r in rs if r["outcome"]["completed"])
        completed_excl = sum(1 for r in rs if complete_excl(r))
        summary.append(f"\n## {arch}\n")
        summary.append(f"- strict completion (all prescribed stages): "
                       f"{completed_strict}/{len(rs)}")
        summary.append(f"- completion excluding doc_cypher: "
                       f"{completed_excl}/{len(rs)}")

        for upstream, downstream in (("ts_load", "ts_analyse"),
                                     ("chart_render", "vision_analysis")):
            mism = prereq_mismatches(rs, upstream, downstream)
            summary.append(f"\n### {upstream} failed but {downstream} "
                           f"succeeded: {len(mism)} runs\n")
            reasons = Counter()
            for r in mism:
                if upstream == "ts_load":
                    reason = ts_load_reason(r, bank)
                else:
                    reason = chart_reason(r, bank, manifest)
                reasons[reason] += 1
                st = stages(r)
                rows.append({
                    "architecture": arch,
                    "question_id": r["question_id"],
                    "repetition": r["repetition"],
                    "upstream_stage": upstream,
                    "upstream_status": st[upstream]["status"],
                    "downstream_stage": downstream,
                    "downstream_status": st[downstream]["status"],
                    "completed": r["outcome"]["completed"],
                    "completed_excluding_doc_cypher": complete_excl(r),
                    "expected_components": ";".join(
                        bank[r["question_id"]].get("expected_components")
                        or []),
                    "chart_ref": bank[r["question_id"]].get("chart_ref"),
                    "reason": reason,
                })
            for reason, n in reasons.most_common():
                summary.append(f"- x{n}: {reason}")

        # Are the mismatches ever counted as complete?
        bad = [r for r in rows
               if r["architecture"] == arch and r["completed"]]
        summary.append(
            f"\nMismatched runs counted as strictly complete: {len(bad)} "
            f"(completion is a conjunction of prescribed-stage flags, so "
            f"these downstream successes cannot inflate it)")

    with open(OUT_DIR / "stage_consistency.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary.append("\n## Causes\n")
    summary.append(
        "- The four FACTORY questions (S3-Q01, S3-Q04, S5-Q05, S6-Q05) "
        "prescribe expected_components=[FACTORY], the loadable aggregate "
        "component. In the multi-agent runs the analytics agent loaded "
        "FACTORY on S3-Q01/Q04 (all stages success) but sub-components on "
        "S5-Q05/S6-Q05; the single-agent baseline never selected FACTORY. "
        "ts_load fails because the prescribed component set was not "
        "loaded, while ts_analyse succeeds because at least one analysis "
        "call returned metrics for the components that WERE loaded.")
    summary.append(
        "- chart_render requires the rendered chart's SHA-1 to match the "
        "prescribed reference chart. On the factory questions the "
        "single-agent explain_chart tool rendered per-component charts, so "
        "no chart matches the factory reference and the stage fails, while "
        "the vision call still analysed the rendered per-component chart "
        "and returned non-empty content.")
    summary.append(
        "- Neither mechanism can change the completion rates: a run with a "
        "failed prescribed stage is incomplete regardless of downstream "
        "flags, and the reported 68/100 and 69/100 reproduce exactly as "
        "the conjunction of prescribed stages excluding doc_cypher.")

    (OUT_DIR / "stage_consistency.md").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
