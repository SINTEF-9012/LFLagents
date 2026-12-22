"""Recompute the RQ2 paired statistics (paper Table 10) from the raw logs.

Reproduces every reported paired difference, bootstrap interval, Wilcoxon
p-value and Cliff effect size, using the definitions recorded in the
replication package:

  - units: the question (4 repetitions aggregated per question before testing);
    10 simple questions (S1, S2) and 15 complex questions (S3, S5, S6);
  - completion: all evaluated stages except doc_cypher (workflow scope);
  - resources and tool paths: restricted to the evaluated workflow - LLM
    calls with purposes cypher_gen/cypher_answer are excluded; tool calls
    named cypher_qa/query_knowledge_graph are excluded; retries are invalid
    baseline tool calls other than query_knowledge_graph; tool counts use
    instrumented underlying-function invocations for both architectures
    (the baseline_tool wrapper record is not counted separately);
  - Delta: median of question-level differences (numerical rows) or pooled
    rate difference (completion row);
  - CI: percentile bootstrap of the median difference over questions, 5000
    resamples with a fixed documented seed (42), so the reported endpoints
    are reproducible;
  - p: two-sided Wilcoxon signed-rank on question-level differences;
    completion p: exact McNemar on paired run slots (descriptive) and exact
    sign test on question-level completion differences (blocked check);
  - Cliff delta: pooled run-level for numerical rows; question-level for
    path stability (reported in the paper as 0.10 and 0.53; the pooled
    run-level values are 0.05 and 0.30).

Writes results/derived/rq1_rq2/paired_statistics.csv and prints the table.

Usage (from the lfl_eval/ folder):

    python analysis/rq2_statistics.py
"""

import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

EVAL_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = EVAL_ROOT / "results" / "raw"
OUT_DIR = EVAL_ROOT / "results" / "derived" / "rq1_rq2"

# Canonical merged dataset (records carry source_session).
MERGED_RUNS = RAW_DIR / "rq1_rq2" / "runs.jsonl"
CYP_PURPOSES = {"cypher_gen", "cypher_answer"}
CYP_TOOLS = {"cypher_qa", "query_knowledge_graph"}
BOOTSTRAP_RESAMPLES = 5000
BOOTSTRAP_SEED = 42


def load(architecture):
    records = [json.loads(line) for line in
               open(MERGED_RUNS) if line.strip()]
    return {(r["question_id"], r["repetition"]): r
            for r in records if r["architecture"] == architecture}


MULTI = load("multi_agent")
SINGLE = load("single_agent")
KEYS = sorted(set(MULTI) & set(SINGLE))
QUESTIONS = sorted({q for q, _ in KEYS})


def group(question_id):
    return "Simple" if question_id.startswith(("S1", "S2")) else "Complex"


def completed(record):
    return all(s["status"] == "success" for s in record["stages"]
               if s["expected"] and s["stage"] != "doc_cypher")


def n_llm(record):
    return sum(1 for c in record["llm_calls"]
               if c.get("purpose") not in CYP_PURPOSES)


def tokens_k(record):
    return sum((c.get("prompt_tokens") or 0) + (c.get("completion_tokens") or 0)
               for c in record["llm_calls"]
               if c.get("purpose") not in CYP_PURPOSES) / 1000.0


def n_tools(record):
    return sum(1 for t in record["tool_calls"]
               if t.get("service") != "baseline_tool"
               and t["tool"] not in CYP_TOOLS)


def n_retries(record):
    return sum(1 for t in record["tool_calls"]
               if t.get("service") == "baseline_tool"
               and t["status"] == "error" and t["tool"] not in CYP_TOOLS)


def latency(record):
    return record["outcome"]["latency_total_s"]


def path_sequence(record):
    return tuple(t["tool"] for t in record["tool_calls"]
                 if t.get("service") != "baseline_tool"
                 and t["tool"] not in CYP_TOOLS)


def path_proportion(index, question_id):
    """Share of the question's repetitions whose path is the modal path."""
    reps = [index[(question_id, rep)] for rep in range(1, 5)]
    counts = Counter(path_sequence(r) for r in reps)
    _, freq = counts.most_common(1)[0]
    return 100.0 * freq / len(reps)


def cliff(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    return float(np.sign(x[:, None] - y[None, :]).mean())


def bootstrap_median_ci(diffs, rng):
    draws = [np.median(diffs[rng.integers(0, len(diffs), len(diffs))])
             for _ in range(BOOTSTRAP_RESAMPLES)]
    return tuple(np.percentile(draws, [2.5, 97.5]))


def exact_mcnemar(multi_only, single_only):
    n = multi_only + single_only
    if n == 0:
        return 1.0
    k = min(multi_only, single_only)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def exact_sign_test(values):
    pos = int((values > 0).sum())
    neg = int((values < 0).sum())
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def numeric_rows(group_name, metric, fn):
    questions = [q for q in QUESTIONS if group(q) == group_name]
    diffs = np.array([
        np.median([fn(MULTI[(q, rep)]) for rep in range(1, 5)])
        - np.median([fn(SINGLE[(q, rep)]) for rep in range(1, 5)])
        for q in questions])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    ci_low, ci_high = bootstrap_median_ci(diffs, rng)
    p_value = 1.0 if np.all(diffs == 0) else stats.wilcoxon(diffs).pvalue
    multi_runs = [fn(MULTI[(q, rep)]) for q in questions for rep in range(1, 5)]
    single_runs = [fn(SINGLE[(q, rep)]) for q in questions for rep in range(1, 5)]
    question_cliff = cliff(
        [np.mean([fn(MULTI[(q, rep)]) for rep in range(1, 5)]) for q in questions],
        [np.mean([fn(SINGLE[(q, rep)]) for rep in range(1, 5)]) for q in questions])
    return {
        "metric": metric, "group": group_name,
        "delta": float(np.median(diffs)),
        "ci_low": float(ci_low), "ci_high": float(ci_high),
        "p_value": float(p_value),
        "cliff_pooled": cliff(multi_runs, single_runs),
        "cliff_question": question_cliff,
        "n_questions": len(questions),
    }


def completion_row(group_name):
    questions = [q for q in QUESTIONS if group(q) == group_name]
    keys = [(q, rep) for q in questions for rep in range(1, 5)]
    multi_rate = 100.0 * np.mean([completed(MULTI[k]) for k in keys])
    single_rate = 100.0 * np.mean([completed(SINGLE[k]) for k in keys])
    multi_only = sum(1 for k in keys if completed(MULTI[k]) and not completed(SINGLE[k]))
    single_only = sum(1 for k in keys if completed(SINGLE[k]) and not completed(MULTI[k]))
    qdiff = np.array([
        100.0 * (np.mean([completed(MULTI[(q, rep)]) for rep in range(1, 5)])
                 - np.mean([completed(SINGLE[(q, rep)]) for rep in range(1, 5)]))
        for q in questions])
    return {
        "metric": "completion_pp", "group": group_name,
        "delta": multi_rate - single_rate,
        "ci_low": None, "ci_high": None,
        "p_value": exact_mcnemar(multi_only, single_only),
        "cliff_pooled": None, "cliff_question": None,
        "n_questions": len(questions),
        "sign_test_p": exact_sign_test(qdiff),
        "discordant_multi_only": multi_only,
        "discordant_single_only": single_only,
    }


def path_row(group_name):
    questions = [q for q in QUESTIONS if group(q) == group_name]
    x_q = [path_proportion(MULTI, q) for q in questions]
    y_q = [path_proportion(SINGLE, q) for q in questions]
    diffs = np.array(x_q) - np.array(y_q)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    ci_low, ci_high = bootstrap_median_ci(diffs, rng)
    p_value = 1.0 if np.all(diffs == 0) else stats.wilcoxon(diffs).pvalue
    x_runs, y_runs = [], []
    for q in questions:
        for index, out in ((MULTI, x_runs), (SINGLE, y_runs)):
            reps = [index[(q, rep)] for rep in range(1, 5)]
            counts = Counter(path_sequence(r) for r in reps)
            modal, _ = counts.most_common(1)[0]
            out.extend(1.0 if path_sequence(r) == modal else 0.0 for r in reps)
    return {
        "metric": "path_stability_pp", "group": group_name,
        "delta": float(np.median(diffs)),
        "ci_low": float(ci_low), "ci_high": float(ci_high),
        "p_value": float(p_value),
        "cliff_pooled": cliff(x_runs, y_runs),
        "cliff_question": cliff(x_q, y_q),
        "n_questions": len(questions),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for group_name in ("Simple", "Complex"):
        rows.append(completion_row(group_name))
        for metric, fn in (("latency_s", latency), ("llm_calls", n_llm),
                           ("tool_calls", n_tools), ("tokens_k", tokens_k),
                           ("retries", n_retries)):
            rows.append(numeric_rows(group_name, metric, fn))
        rows.append(path_row(group_name))

    fieldnames = ["metric", "group", "delta", "ci_low", "ci_high",
                  "p_value", "cliff_pooled", "cliff_question", "n_questions",
                  "sign_test_p", "discordant_multi_only",
                  "discordant_single_only"]
    with open(OUT_DIR / "paired_statistics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})

    print(f"{'metric':20}{'group':8}{'delta':>8}{'CI':>20}{'p':>9}"
          f"{'cliff_pool':>11}{'cliff_q':>9}")
    for r in rows:
        ci = ("-" if r["ci_low"] is None
              else f"[{r['ci_low']:.2f},{r['ci_high']:.2f}]")
        cp = "-" if r["cliff_pooled"] is None else f"{r['cliff_pooled']:.2f}"
        cq = "-" if r["cliff_question"] is None else f"{r['cliff_question']:.2f}"
        print(f"{r['metric']:20}{r['group']:8}{r['delta']:8.2f}{ci:>20}"
              f"{r['p_value']:9.4f}{cp:>11}{cq:>9}")
        if r["metric"] == "completion_pp":
            print(f"{'':28}McNemar discordances "
                  f"{r['discordant_multi_only']} vs {r['discordant_single_only']}; "
                  f"question-blocked sign test p={r['sign_test_p']:.3f}")
    print(f"\nwrote {len(rows)} rows -> {OUT_DIR / 'paired_statistics.csv'}")
    print(f"bootstrap: {BOOTSTRAP_RESAMPLES} question-level resamples, "
          f"fixed seed {BOOTSTRAP_SEED}")


if __name__ == "__main__":
    main()
