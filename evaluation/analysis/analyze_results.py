"""Recompute the paper's reported tables from the released run-level records.

Reads the sanitized datasets under evaluation/results/raw/:
  - rq1_rq2/runs.jsonl  (200 runs: 100 multi-agent + 100 single-agent)
  - rq3/runs.jsonl      (625 runs: five deployment configurations)

and prints, as Markdown, the numbers reported in:
  - Table: RQ1 multi-agent runs by scenario
  - Table: RQ1/RQ2 first recorded failure cause by scenario
  - Table: RQ1/RQ2 stage success / unsuccessful / skipped counts
  - Table: RQ2 architecture comparison by task complexity
  - Table: RQ2 paired differences (fixed-seed bootstrap, seed 42)
  - Table: RQ3 latency and unsuccessful execution by deployment/tier
  - Table: RQ3 operational behavior
  - Table: RQ3 vision-call outcomes
  - Table: RQ3 between-configuration latency comparisons
  - Table: RQ3 queueing surrogate (T4 moments and capacity)

Definitions follow the paper:
  - A run is complete when every prescribed stage succeeds, the run did not
    time out and no unhandled exception occurred.  Stages outside the
    evaluated workflow are excluded from this conjunction, and calls belonging
    to those stages are excluded from resource counts and tool paths.
  - Tool calls count instrumented underlying-function invocations (the
    baseline's native tool-call wrapper is not counted separately); failed,
    repeated and off-route calls are included.
  - LLM calls, tokens and retries exclude calls of stages outside the
    evaluated workflow; classifier, vision and synthesis calls are included.
  - Paired statistics use the question as the unit: medians over the four
    repetitions per question, median of question-level differences, percentile
    bootstrap over questions (5,000 resamples, fixed seed 42), two-sided
    Wilcoxon signed-rank test, Cliff delta (pooled run-level for numerical
    metrics, question-level for path stability).

Usage (from the evaluation/ folder):

    python analysis/analyze_results.py
"""

from decimal import Decimal, ROUND_HALF_UP
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

EVAL_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = EVAL_ROOT / "results" / "raw"

OUT_OF_SCOPE_STAGES = {"doc_cypher"}
OUT_OF_SCOPE_LLM_PURPOSES = {"cypher_gen", "cypher_answer"}
OUT_OF_SCOPE_TOOLS = {"cypher_qa", "query_knowledge_graph"}

STAGES = ["route", "doc_vector", "doc_cypher", "dt_access", "time_parse",
          "ts_load", "ts_analyse", "chart_render", "vision_analysis",
          "synthesise", "recommend"]
MODELS = ["D1-kimi", "D2-qwen", "D3-mistral", "D4-deepseek", "D5-glm"]
TIERS = ["T1", "T2", "T3", "T3-text", "T4"]
BOOTSTRAP_RESAMPLES = 5000
BOOTSTRAP_SEED = 42


def load(name):
    path = RAW_DIR / name / "runs.jsonl"
    return [__import__("json").loads(line) for line in open(path) if line.strip()]


RQ12 = load("rq1_rq2")
RQ3 = load("rq3")


def stages(record):
    return {s["stage"]: s for s in record["stages"]}


def completed(record):
    st = stages(record)
    return (all(s["status"] == "success" for name, s in st.items()
                if s["expected"] and name not in OUT_OF_SCOPE_STAGES)
            and not record["outcome"]["timeout"]
            and record["outcome"]["exception"] is None)


def n_tools(record):
    return sum(1 for t in record["tool_calls"]
               if t.get("service") != "baseline_tool"
               and t["tool"] not in OUT_OF_SCOPE_TOOLS)


def n_llm(record):
    return sum(1 for c in record["llm_calls"]
               if c.get("purpose") not in OUT_OF_SCOPE_LLM_PURPOSES)


def prompt_k(record):
    return sum(c.get("prompt_tokens") or 0 for c in record["llm_calls"]
               if c.get("purpose") not in OUT_OF_SCOPE_LLM_PURPOSES) / 1000


def completion_tokens(record):
    return sum(c.get("completion_tokens") or 0 for c in record["llm_calls"]
               if c.get("purpose") not in OUT_OF_SCOPE_LLM_PURPOSES)


def reasoning_tokens(record):
    return sum(c.get("reasoning_tokens") or 0 for c in record["llm_calls"]
               if c.get("purpose") not in OUT_OF_SCOPE_LLM_PURPOSES)


def tokens_k(record):
    return (prompt_k(record) * 1000 + completion_tokens(record)) / 1000


def n_retries(record):
    return sum(1 for t in record["tool_calls"]
               if t.get("service") == "baseline_tool"
               and t["status"] == "error"
               and t["tool"] not in OUT_OF_SCOPE_TOOLS)


def latency(record):
    return record["outcome"]["latency_total_s"]


def path_sequence(record):
    return tuple(t["tool"] for t in record["tool_calls"]
                 if t.get("service") != "baseline_tool"
                 and t["tool"] not in OUT_OF_SCOPE_TOOLS)


def question_path_proportions(records):
    """Modal tool-sequence share (percent) for each question."""
    by_q = {}
    for r in records:
        by_q.setdefault(r["question_id"], []).append(r)
    out = {}
    for q, rs in by_q.items():
        seqs = [path_sequence(r) for r in rs]
        counts = {}
        for s in seqs:
            counts[s] = counts.get(s, 0) + 1
        out[q] = 100.0 * max(counts.values()) / len(seqs)
    return out


def group_of(record):
    return "Simple" if record["scenario"] in ("S1", "S2") else "Complex"


def md(header, rows):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(out)


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ---------------------------------------------------------------------------
# RQ1: multi-agent runs by scenario
# ---------------------------------------------------------------------------
def rq1_scenario_table():
    print("\n## RQ1: Multi-agent runs by scenario (D3)\n")
    multi = [r for r in RQ12 if r["architecture"] == "multi_agent"]
    rows = []
    for sc in ["S1", "S2", "S3", "S5", "S6", "All"]:
        rs = multi if sc == "All" else [r for r in multi if r["scenario"] == sc]
        comp = 100 * np.mean([completed(r) for r in rs])
        route = 100 * np.mean([stages(r).get("route", {}).get("status") == "success"
                               for r in rs])
        props = question_path_proportions(rs)
        path = np.mean(list(props.values()))
        lat = np.array([latency(r) for r in rs])
        rows.append([sc, len(rs), f"{comp:.1f}", len(rs) - round(comp * len(rs) / 100),
                     f"{route:.0f}", f"{path:.0f}",
                     f"{np.mean([n_tools(r) for r in rs]):.2f}",
                     f"{np.mean([n_llm(r) for r in rs]):.2f}",
                     f"{np.mean([(r.get('routing') or {}).get('method') == 'llm_fallback' for r in rs]):.2f}",
                     f"{r1(np.median(lat))} [{r1(np.percentile(lat,25))}, {r1(np.percentile(lat,75))}]",
                     r1(np.percentile(lat,95))])
    print(md(["Scenario", "Runs", "Comp.%", "Incomplete", "Route%", "Path%",
              "Tools", "LLMs", "FB", "Median [IQR] (s)", "P95 (s)"], rows))


# ---------------------------------------------------------------------------
# RQ1/RQ2: first recorded failure cause by scenario
# ---------------------------------------------------------------------------
def first_failure_category(record):
    if completed(record):
        return None
    arch = record["architecture"]
    st = stages(record)
    if arch == "single_agent":
        invalid = any(t["status"] == "error"
                      and t.get("error_type") == "invalid_tool_call"
                      and t["tool"] not in OUT_OF_SCOPE_TOOLS
                      for t in record["tool_calls"])
        if invalid:
            return "tool"
    if st.get("route", {}).get("status") == "fail":
        return "route"
    for stage in STAGES:
        s = st.get(stage)
        if not s or not s["expected"] or stage in OUT_OF_SCOPE_STAGES:
            continue
        if s["status"] != "success":
            return "skip" if s["status"] == "skipped" else "empty"
    return "empty"


def first_failure_table():
    print("\n## RQ1/RQ2: First recorded failure cause by scenario\n")
    rows = []
    for sc in ["S1", "S2", "S3", "S5", "S6", "All"]:
        row = [sc]
        for arch, cats in (("multi_agent", ["route", "empty", "skip"]),
                           ("single_agent", ["tool", "empty", "skip"])):
            rs = [r for r in RQ12 if r["architecture"] == arch
                  and (sc == "All" or r["scenario"] == sc)]
            cc = {c: sum(1 for r in rs if first_failure_category(r) == c)
                  for c in cats}
            row += [cc[c] for c in cats] + [sum(cc.values())]
        rows.append(row)
    print(md(["Scenario", "M route", "M empty", "M skip", "M total",
              "S tool", "S empty", "S skip", "S total"], rows))


# ---------------------------------------------------------------------------
# RQ1/RQ2: stage outcomes
# ---------------------------------------------------------------------------
def stage_table():
    print("\n## RQ1/RQ2: Stage outcomes by architecture\n")
    rows = []
    for stage in STAGES:
        if stage in OUT_OF_SCOPE_STAGES:
            continue
        row = [stage]
        for arch in ("multi_agent", "single_agent"):
            exp = [(stages(r)[stage]["status"])
                   for r in RQ12 if r["architecture"] == arch
                   and stages(r).get(stage, {}).get("expected")]
            n = len(exp)
            succ = exp.count("success")
            fail = exp.count("fail")
            skip = exp.count("skipped")
            row += [n, f"{succ} ({pct(succ, n)})", fail, skip]
        rows.append(row)
    print(md(["Stage", "M expected", "M success (%)", "M unsucc.", "M skipped",
              "S expected", "S success (%)", "S unsucc.", "S skipped"], rows))


def pct(n, d):
    return None if not d else round(100.0 * n / d, 1)


def r1(x):
    """Round half up to one decimal (matches the paper's table rounding)."""
    return str(Decimal(str(round(float(x), 2))).quantize(
        Decimal("0.1"), rounding=ROUND_HALF_UP))


# ---------------------------------------------------------------------------
# RQ2: architecture comparison
# ---------------------------------------------------------------------------
def arch_table():
    print("\n## RQ2: Architecture comparison by task complexity\n")
    rows = []
    for grp in ("Simple", "Complex", "All"):
        for arch in ("single_agent", "multi_agent"):
            rs = [r for r in RQ12 if r["architecture"] == arch
                  and (grp == "All" or group_of(r) == grp)]
            lat = np.array([latency(r) for r in rs])
            props = question_path_proportions(rs)
            rows.append([grp, "Single" if arch == "single_agent" else "Multi",
                         len(rs), f"{100*np.mean([completed(r) for r in rs]):.1f}",
                         f"{np.mean([n_retries(r) for r in rs]):.2f}",
                         f"{np.mean([n_llm(r) for r in rs]):.2f}",
                         f"{np.mean([n_tools(r) for r in rs]):.2f}",
                         f"{np.mean([tokens_k(r) for r in rs]):.1f}",
                         f"{r1(np.median(lat))} [{r1(np.percentile(lat,25))}, {r1(np.percentile(lat,75))}]",
                         r1(np.percentile(lat,95)),
                         f"{np.mean(list(props.values())):.1f}"])
    print(md(["Group", "Arch", "Runs", "Comp.%", "Retry", "LLMs", "Tools",
              "Tok. k", "Median [IQR] (s)", "P95 (s)", "Path%"], rows))


# ---------------------------------------------------------------------------
# RQ2: paired differences (fixed seed 42)
# ---------------------------------------------------------------------------
def cliff(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    return float(np.sign(x[:, None] - y[None, :]).mean())


def paired_rows(group_name, fn):
    M = {(r["question_id"], r["repetition"]): r
         for r in RQ12 if r["architecture"] == "multi_agent"}
    S = {(r["question_id"], r["repetition"]): r
         for r in RQ12 if r["architecture"] == "single_agent"}
    qs = [q for q in sorted({q for q, _ in M}) if
          (group_name == "Simple") == q.startswith(("S1", "S2"))]
    diffs = np.array([
        np.median([fn(M[(q, rep)]) for rep in range(1, 5)])
        - np.median([fn(S[(q, rep)]) for rep in range(1, 5)])
        for q in qs])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boots = [np.median(diffs[rng.integers(0, len(diffs), len(diffs))])
             for _ in range(BOOTSTRAP_RESAMPLES)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 1.0 if np.all(diffs == 0) else stats.wilcoxon(diffs).pvalue
    x = [fn(M[(q, rep)]) for q in qs for rep in range(1, 5)]
    y = [fn(S[(q, rep)]) for q in qs for rep in range(1, 5)]
    return np.median(diffs), lo, hi, p, cliff(x, y)


def paired_table():
    print("\n## RQ2: Paired differences (multi-agent minus single-agent)\n")
    rows = []
    # completion:
    for grp in ("Simple", "Complex"):
        keys = [(q, rep) for (q, rep) in
                sorted({(r["question_id"], r["repetition"]) for r in RQ12})
                if (grp == "Simple") == q.startswith(("S1", "S2"))]
        mm = {k: r for r in RQ12 if r["architecture"] == "multi_agent"
              for k in [(r["question_id"], r["repetition"])]}
        ss = {k: r for r in RQ12 if r["architecture"] == "single_agent"
              for k in [(r["question_id"], r["repetition"])]}
        rm = np.mean([completed(mm[k]) for k in keys])
        rs = np.mean([completed(ss[k]) for k in keys])
        b = sum(completed(mm[k]) and not completed(ss[k]) for k in keys)
        c = sum(completed(ss[k]) and not completed(mm[k]) for k in keys)
        n = b + c
        p = 1.0 if n == 0 else min(1.0, 2 * sum(__import__("math").comb(n, i)
                                               for i in range(min(b, c) + 1)) / 2 ** n)
        rows.append(["Completion (pp)", grp, f"{100*(rm-rs):.1f}", "---", "---",
                     fmt_p(p), f"{b} vs {c}"])
    for label, fn, groups in (("Latency (s)", latency, ("Simple", "Complex")),
                              ("LLM calls", n_llm, ("Simple", "Complex")),
                              ("Tool calls", n_tools, ("Simple", "Complex")),
                              ("Tokens (k)", tokens_k, ("Simple", "Complex")),
                              ("Retries", n_retries, ("Complex",))):
        for grp in groups:
            d, lo, hi, p, cl = paired_rows(grp, fn)
            rows.append([label, grp, ("+" if d > 0 else "") + r1(d) if d else "0.0",
                         f"[{r1(lo)}, {r1(hi)}]", f"{cl:.2f}", fmt_p(p), ""])
    # path stability (percent per question, question-level cliff)
    print(md(["Metric", "Group", "Delta", "95% CI", "Cliff delta", "p", ""], rows))
    # print path row separately with question-level delta and pooled cliff
    props = {}
    for arch in ("multi_agent", "single_agent"):
        props[arch] = question_path_proportions(
            [r for r in RQ12 if r["architecture"] == arch])
    for grp in ("Simple", "Complex"):
        qs = [q for q in props["multi_agent"]
              if (grp == "Simple") == q.startswith(("S1", "S2"))]
        x = np.array([props["multi_agent"][q] for q in qs])
        y = np.array([props["single_agent"][q] for q in qs])
        diffs = x - y
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        boots = [np.median(diffs[rng.integers(0, len(diffs), len(diffs))])
                 for _ in range(BOOTSTRAP_RESAMPLES)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        p = 1.0 if np.all(diffs == 0) else stats.wilcoxon(diffs).pvalue
        def run_indicators(arch):
            out = []
            by_q = {}
            for r in RQ12:
                if r["architecture"] == arch:
                    by_q.setdefault(r["question_id"], []).append(r)
            for q in qs:
                rs = by_q[q]
                seqs = [path_sequence(r) for r in rs]
                modal = max(set(seqs), key=seqs.count)
                out += [1.0 if s == modal else 0.0 for s in seqs]
            return out
        print(f"| Path stability (pp) | {grp} | {'+' if np.median(diffs) > 0 else ''}{r1(np.median(diffs))} | "
              f"[{r1(lo)}, {r1(hi)}] | {cliff(x, y):.2f} (question); "
              f"{cliff(run_indicators('multi_agent'), run_indicators('single_agent')):.2f} (run) | {fmt_p(p)} | |")


# ---------------------------------------------------------------------------
# RQ3 tables
# ---------------------------------------------------------------------------
def rq3_latency_table():
    print("\n## RQ3: Latency and unsuccessful execution by deployment and tier\n")
    rows = []
    for tier in TIERS:
        for m in MODELS:
            rs = [r for r in RQ3 if r["tier"] == tier
                  and r["config"]["model_id"] == m]
            a = np.array([latency(r) for r in rs])
            comp = 100 * np.mean([completed(r) for r in rs])
            rows.append([tier, m[:2], f"{np.median(a):.1f}", f"{a.mean():.1f}",
                         f"{np.percentile(a,75)-np.percentile(a,25):.1f}",
                         f"{np.percentile(a,95):.1f}",
                         f"{a.std(ddof=1)/a.mean():.2f}",
                         f"{100*np.mean(a>60):.0f}", f"{100*np.mean(a>120):.0f}",
                         f"{100*np.mean([r['outcome']['timeout'] for r in rs]):.0f}",
                         f"{100-comp:.0f}"])
    print(md(["Tier", "ID", "Median", "Mean", "IQR", "P95", "CV", ">60%",
              ">120%", "Time%", "Fail%"], rows))


def rq3_ops_table():
    print("\n## RQ3: Operational behavior by configuration\n")
    rows = []
    for m in MODELS:
        rs = [r for r in RQ3 if r["config"]["model_id"] == m]
        llm = [c for r in rs for c in r["llm_calls"]
               if c.get("purpose") not in OUT_OF_SCOPE_LLM_PURPOSES]
        comp_tok = sum(c.get("completion_tokens") or 0 for c in llm)
        rea_tok = sum(c.get("reasoning_tokens") or 0 for c in llm)
        dur = sum(c.get("duration") or 0 for c in llm)
        rows.append([m[:2],
                     f"{100*np.mean([completed(r) for r in rs]):.1f}",
                     sum(1 for r in rs if r["outcome"]["timeout"]),
                     f"{100*np.mean([any(c.get('http_status')==429 for c in r['llm_calls']) for r in rs]):.1f}",
                     f"{np.mean([n_llm(r) for r in rs]):.2f}",
                     f"{np.mean([n_tools(r) for r in rs]):.2f}",
                     f"{np.mean([prompt_k(r) for r in rs]):.1f}",
                     f"{np.mean([completion_tokens(r) for r in rs])/1000:.1f}",
                     "n/r" if comp_tok == 0 or rea_tok == 0 else r1(100*rea_tok/comp_tok),
                     f"{comp_tok/dur if dur else 0:.0f}"])
    print(md(["ID", "Comp.%", "Timeout", "429%", "LLM", "Tools", "Prompt k",
              "Output k", "Reason%", "Tok/s"], rows))


def rq3_vision_table():
    print("\n## RQ3: Vision-call outcomes and image-associated overhead\n")
    rows = []
    for m in MODELS:
        rs = [r for r in RQ3 if r["config"]["model_id"] == m]
        vis = [c for r in rs for c in r["llm_calls"]
               if c.get("purpose") == "vision_analysis"]
        dur = np.array([c.get("duration") or 0 for c in vis])
        nonempty = sum(1 for c in vis if c.get("http_status") == 200
                       and not c.get("content_empty") and not c.get("error_type"))
        trunc = sum(1 for c in vis if c.get("finish_reason") == "length")
        oh, pk = [], []
        for q in sorted({r["question_id"] for r in rs if r["tier"] == "T3"}):
            t3 = [r for r in rs if r["question_id"] == q]
            tt = [r for r in rs if r["question_id"] == q + "-text"]
            oh.append(np.median([latency(r) for r in t3]) -
                      np.median([latency(r) for r in tt]))
            pk.append((np.median([r["derived"]["prompt_tokens"] for r in t3]) -
                       np.median([r["derived"]["prompt_tokens"] for r in tt])) / 1000)
        vision_runs = [r for r in rs if any(c.get("purpose") == "vision_analysis"
                                           for c in r["llm_calls"])]
        mention = sum(1 for r in vision_runs
                      if any(g.get("hit") for g in (r.get("grounding") or [])))
        rows.append([m[:2], f"{100*nonempty/len(vis):.1f}",
                     f"{np.median(dur):.1f} [{np.percentile(dur,25):.1f}, {np.percentile(dur,75):.1f}]",
                     f"{np.median(oh):.1f}", f"{np.median(pk):.1f}",
                     f"{100*mention/len(vision_runs):.1f}",
                     f"{100*trunc/len(vis):.1f}"])
    print(md(["ID", "Nonempty %", "Vision median [IQR] s", "Overhead s",
              "Input +k", "Chart mention %", "Trunc. %"], rows))


def rq3_tests_table():
    print("\n## RQ3: Between-configuration latency comparisons\n")
    rows = []
    for tier in TIERS:
        groups = [[latency(r) for r in RQ3
                   if r["tier"] == tier and r["config"]["model_id"] == m]
                  for m in MODELS]
        H, p = stats.kruskal(*groups)
        pairs = []
        for i, j in combinations(range(len(MODELS)), 2):
            _, pv = stats.mannwhitneyu(groups[i], groups[j], alternative="two-sided")
            pairs.append((f"{MODELS[i][:2]}--{MODELS[j][:2]}", pv))
        order = sorted(range(len(pairs)), key=lambda k: pairs[k][1])
        adj = [0.0] * len(pairs)
        running = 0.0
        for rank, idx in enumerate(order):
            running = max(running, min(1.0, (len(pairs) - rank) * pairs[idx][1]))
            adj[idx] = running
        not_distinct = [pairs[k][0] for k in range(len(pairs)) if adj[k] >= 0.05]
        rows.append([tier, f"{H:.1f}", fmt_p(p),
                     ", ".join(not_distinct) if not_distinct else "none"])
    print(md(["Tier", "Kruskal-Wallis H", "p", "Pairs not distinct after Holm"], rows))


def rq3_queue_table():
    print("\n## RQ3: Queueing surrogate (T4 moments, tau = 120 s)\n")
    rows = []
    for m in MODELS:
        a = np.array([latency(r) for r in RQ3 if r["tier"] == "T4"
                      and r["config"]["model_id"] == m])
        mean = a.mean()
        sd = a.std(ddof=1)
        cv = sd / mean
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        boots = [rng.choice(a, len(a)).mean() for _ in range(BOOTSTRAP_RESAMPLES)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        if mean < 120:
            rho = 2 * (120 / mean - 1) / (1 + cv ** 2 + 2 * (120 / mean - 1))
            lam = 60 * rho / mean
            rho_s, lam_s = f"{rho:.2f}", f"{lam:.2f}"
        else:
            rho_s = lam_s = "---"
        rows.append([m[:2], r1(mean), r1(sd), f"{cv:.2f}",
                     rho_s, lam_s, f"[{r1(lo)}, {r1(hi)}]"])
    print(md(["ID", "Mean S (s)", "SD (s)", "CV", "rho_max", "lambda_max req/min",
              "95% CI of mean (fixed seed 42)"], rows))


if __name__ == "__main__":
    rq1_scenario_table()
    first_failure_table()
    stage_table()
    arch_table()
    paired_table()
    rq3_latency_table()
    rq3_ops_table()
    rq3_vision_table()
    rq3_tests_table()
    rq3_queue_table()
