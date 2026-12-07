"""Smoke test: per-model capability checks P1-P7 (spec §12, Phase 2).

Runs live checks against each configured IDUN model and writes the model
capability table to results/derived/smoke/model_capabilities.csv (+ .tex).

Checks (spec §12 Phase 2):
    P1  basic chat call -> 200 and non-empty content
    P2  the _llm_classify_query prompt -> parseable JSON in 5/5 calls
        (after strip_reasoning)
    P3  3 fixed S1 questions through Neo4jCypherTool -> valid Cypher executed
    P4  base64 PNG chart accepted (no 4xx)
    P5  image grounding: >= 2/3 checklist facts correct for 2 reference charts
    P6  native tool calling: valid call to a dummy tool, 3/3
    P7  record latency, usage fields, reasoning_content, finish_reason,
        429s seen, observed image-size acceptance

Inclusion rules (spec §12):
    fails P1        -> excluded entirely
    fails P4 or P5  -> excluded from T3/T4/S3/S5/S6 (reported)
    fails P6        -> cannot be the RQ2 baseline model

Usage:
    python -m lfl_eval.smoke_test --models all
    python -m lfl_eval.smoke_test --models D2-qwen,D4-deepseek
"""

import argparse
import csv
import json
import os
import re
import time

from lfl_eval import env

env.setup()

from utils.llm_config import get_llm_instance, strip_reasoning  # noqa: E402

P2_QUERIES = [
    "What is the current temperature in the factory?",
    "How do I configure the SIMATIC S7-1500 PLC?",
    "Analyze the temperature trends over the last week.",
    "Is the vacuum gripper robot connected right now?",
    "Show me the humidity levels between December 1st and 15th.",
]

P3_QUESTIONS = [
    "What are the main components of the fischertechnik training factory?",
    "Which sensors does the sorting line with color detection use?",
    "How is the vacuum gripper robot configured in the training factory?",
]

# P5: three verifiable facts per reference chart. Each fact is
# (question, [accepted answer spellings]).
P5_CHART_A_FACTS = [
    ("How many distinct lines or data series are shown in the chart?", ["3", "three"]),
    ("Which series reaches the highest peak value?", ["vgr"]),
    ("Does the chart show a time window from 14:00 to 14:30?", ["yes"]),
]
P5_CHART_B_FACTS = [
    ("How many bars are shown in the chart?", ["4", "four"]),
    ("Which component has the tallest bar?", ["sld"]),
    ("What is the title of the y axis?", ["active minutes"]),
]

DUMMY_TOOL = {
    "type": "function",
    "function": {
        "name": "report_temperature",
        "description": "Report the current factory temperature in Celsius.",
        "parameters": {
            "type": "object",
            "properties": {
                "celsius": {"type": "number", "description": "Temperature in Celsius"},
            },
            "required": ["celsius"],
        },
    },
}
P6_PROMPTS = [
    "The factory temperature is 21.5 degrees Celsius. Call report_temperature with this value.",
    "The factory temperature is 18.0 degrees Celsius. Call report_temperature with this value.",
    "The factory temperature is 25.7 degrees Celsius. Call report_temperature with this value.",
]
P6_EXPECTED = [21.5, 18.0, 25.7]


# --------------------------------------------------------------------------
# Shared plumbing
# --------------------------------------------------------------------------

def invoke_with_retry(llm, messages, state):
    """Invoke with the harness-wide single retry on 429/503 (spec §7.3).

    Never silently retries: every attempt is recorded in `state`.
    """
    attempts = 0
    while True:
        attempts += 1
        start = time.perf_counter()
        try:
            response = llm.invoke(messages)
            state.setdefault("latencies", []).append(time.perf_counter() - start)
            return response, attempts
        except Exception as e:
            state.setdefault("latencies", []).append(time.perf_counter() - start)
            status = getattr(e, "status_code", None) or _status_from_error(e)
            if status in (429, 503):
                state["http_429_seen"] = True
                if attempts == 1:
                    print("      429/503 -> single retry after 10s backoff")
                    time.sleep(10)
                    continue
            raise


def _status_from_error(e):
    text = str(e)
    match = re.search(r"\(HTTP status code: (\d+)\)|Error code: (\d+)", text)
    return int(match.group(1) or match.group(2)) if match else None


def usage_of(response) -> dict:
    """Extract the OpenAI-style usage dict from a LangChain message."""
    meta = getattr(response, "response_metadata", None) or {}
    usage = meta.get("token_usage") or {}
    if not usage:
        usage = (getattr(response, "additional_kwargs", None) or {}).get("token_usage") or {}
    return usage


def finish_reason_of(response) -> str:
    meta = getattr(response, "response_metadata", None) or {}
    return meta.get("finish_reason") or ""


def reasoning_chars_of(response) -> int:
    """Count leaked reasoning characters, if the endpoint reports them."""
    kwargs = getattr(response, "additional_kwargs", None) or {}
    meta = getattr(response, "response_metadata", None) or {}
    for source in (kwargs, meta):
        for key in ("reasoning_content", "reasoning"):
            value = source.get(key)
            if isinstance(value, str) and value:
                return len(value)
    return 0


def mean(values):
    return round(sum(values) / len(values), 3) if values else None


# --------------------------------------------------------------------------
# Reference charts (deterministic, fully known content)
# --------------------------------------------------------------------------

def build_reference_charts(cache_dir):
    """Render the two smoke-test charts and return (path, facts, metadata)."""
    import pandas as pd
    import plotly.graph_objects as go
    from utils.llm_image_explanation import ChartImageSaver

    os.makedirs(cache_dir, exist_ok=True)
    saver = ChartImageSaver(scale=1)

    # Chart A: three position series, 14:00-14:30, VGR peaks highest (2000)
    t = pd.date_range("2022-12-02 14:00:00", periods=19, freq="90s")
    fig_a = go.Figure()
    fig_a.add_trace(go.Scatter(x=t, y=[100 + i * 100 for i in range(19)], name="VGR"))
    fig_a.add_trace(go.Scatter(x=t, y=[100 + i * 70 for i in range(19)], name="HBW"))
    fig_a.add_trace(go.Scatter(x=t, y=[100 + i * 35 for i in range(19)], name="SLD"))
    fig_a.update_layout(
        title="Component positions 2022-12-02 14:00 to 14:30",
        xaxis_title="Time", yaxis_title="Position",
    )
    path_a = os.path.join(cache_dir, "smoke_chart_a.png")
    saver.save_chart(fig_a, path_a)

    # Chart B: four bars, SLD tallest; y axis titled 'Active minutes'
    fig_b = go.Figure(go.Bar(
        x=["VGR", "HBW", "MPO", "SLD"], y=[12, 8, 5, 18],
    ))
    fig_b.update_layout(
        title="Active minutes per component", yaxis_title="Active minutes",
    )
    path_b = os.path.join(cache_dir, "smoke_chart_b.png")
    saver.save_chart(fig_b, path_b)

    return path_a, path_b


def vision_prompt(path):
    """Build the standard vision message with the PNG base64-encoded."""
    import base64

    with open(path, "rb") as f:
        image = base64.b64encode(f.read()).decode()
    return [{
        "role": "user",
        "content": [
            {"type": "text", "text": "PLACEHOLDER"},
            {"type": "image_url",
             "image_url": {"url": f"data:image/png;base64,{image}"}},
        ],
    }]


def grade_facts(response_text, facts):
    """Return (correct_count, [per-fact bools]) for one chart response."""
    text = strip_reasoning(response_text)[0].lower()
    results = []
    for _question, accepted in facts:
        results.append(any(str(a).lower() in text for a in accepted))
    return sum(results), results


# --------------------------------------------------------------------------
# Individual checks
# --------------------------------------------------------------------------

def check_p1_p7_basics(llm, state):
    """P1 + the P7 measurements that piggyback on a plain chat call."""
    from langchain_core.messages import HumanMessage

    response, _attempts = invoke_with_retry(
        llm, [HumanMessage(content="Reply with the single word OK.")], state
    )
    content = strip_reasoning(response.content)[0]
    return {
        "p1_pass": bool(content.strip()),
        "p1_content": content.strip()[:40],
        "p1_latency_s": state["latencies"][-1],
        "usage_present": bool(usage_of(response)),
        "finish_reason": finish_reason_of(response),
        "reasoning_chars": reasoning_chars_of(response),
    }


SENTINEL = "XXQUERYXX"


def capture_classification_prompt():
    """Grab the exact _llm_classify_query prompt via a recording LLM.

    Returns the prompt with the sentinel query still embedded; callers
    substitute the real query with replace() (the prompt contains literal
    JSON braces, so str.format must not be used).
    """
    from agents.integrated_agent import IntegratedManufacturingAgent

    class _Recorder:
        def predict(self, text):
            self.prompt = text
            return '{"realtime": false, "documentation": false, "analytics": false}'

    shell = IntegratedManufacturingAgent.__new__(IntegratedManufacturingAgent)
    recorder = _Recorder()
    shell.llm = recorder
    shell._llm_classify_query(SENTINEL)
    assert SENTINEL in recorder.prompt
    return recorder.prompt


def check_p2(llm, prompt_with_sentinel, state):
    """5 classification calls; JSON must parse after strip_reasoning (5/5)."""
    passed = 0
    for query in P2_QUERIES:
        prompt = prompt_with_sentinel.replace(SENTINEL, query)
        response, _attempts = invoke_with_retry(
            llm, [{"role": "user", "content": prompt}], state
        )
        clean, _leaked = strip_reasoning(response.content or "")
        match = re.search(r"\{.*\}", clean, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
                if isinstance(parsed, dict):
                    passed += 1
                    continue
            except json.JSONDecodeError:
                pass
        print(f"      P2 parse failed for: {query!r}")
    return {"p2_pass_count": passed, "p2_pass": passed == len(P2_QUERIES)}


def make_graph_spy(real):
    """Delegating observer for the Neo4j graph used by Neo4jCypherTool.

    Every call goes to the real graph (nothing is mocked); we only record
    which Cypher statements actually execute, so P3 can grade the spec's
    pass condition: 'valid Cypher executed without error'.

    GraphCypherQAChain's pydantic model validates that its graph is a
    GraphStore instance, so a plain wrapper class is rejected. The spy
    therefore subclasses the real graph's class but is created with
    object.__new__ — skipping the connecting __init__ — and delegates all
    attribute reads and calls to the real instance.
    """

    class GraphSpy(type(real)):
        def query(self, query, *args, **kwargs):
            self.executed.append(query)
            return self._real.query(query, *args, **kwargs)

        def __getattr__(self, name):
            if name in ("_real", "executed"):
                raise AttributeError(name)
            return getattr(self._real, name)

    spy = object.__new__(GraphSpy)
    object.__setattr__(spy, "_real", real)
    object.__setattr__(spy, "executed", [])
    return spy


def p3_question_passed(new_queries, error):
    """Spec Phase-2 P3: pass = valid Cypher executed without error.

    Answer quality is NOT graded here (that is Phase 4's job): a query
    that runs cleanly but returns zero rows passes; an empty/nulled
    query (rejected by the Cypher validator) or an execution error fails.
    """
    if error is not None:
        return False
    return any(q and q.strip() for q in new_queries)


def check_p3(state):
    """3 fixed S1 questions through the real Neo4jCypherTool."""
    import agents.retriever_agent as retriever_module

    spy = make_graph_spy(retriever_module.neo4j_graph)
    original_graph = retriever_module.neo4j_graph
    retriever_module.neo4j_graph = spy
    passed = 0
    try:
        tool = retriever_module.Neo4jCypherTool()
        for question in P3_QUESTIONS:
            seen = len(spy.executed)
            error = None
            try:
                tool.run(question, source_filter="uc1")
            except Exception as e:
                error = f"{type(e).__name__}: {str(e)[:160]}"
            if p3_question_passed(spy.executed[seen:], error):
                passed += 1
            elif error:
                print(f"      P3 error: {error[:120]}")
            else:
                print(
                    f"      P3 no valid Cypher executed "
                    f"(empty or rejected by validator) for: {question!r}"
                )
    finally:
        retriever_module.neo4j_graph = original_graph
    return {"p3_pass_count": passed, "p3_pass": passed == len(P3_QUESTIONS)}


def check_p4_p5_p7_image(llm, path_a, path_b, state):
    """P4 (image accepted), P5 (grounding, 2 charts), P7 (image-size probe)."""
    results = {}

    # P4: minimal vision call on chart A
    message = vision_prompt(path_a)
    message[0]["content"][0]["text"] = "Describe this chart in one sentence."
    try:
        response, _attempts = invoke_with_retry(llm, message, state)
        results["p4_pass"] = bool(strip_reasoning(response.content or "")[0].strip())
    except Exception as e:
        print(f"      P4 failed: {type(e).__name__}: {str(e)[:160]}")
        results["p4_pass"] = False

    # P5: one combined question per chart, graded fact by fact
    for name, path, facts in (
        ("a", path_a, P5_CHART_A_FACTS),
        ("b", path_b, P5_CHART_B_FACTS),
    ):
        questions = " ".join(
            f"{i + 1}) {q}" for i, (q, _a) in enumerate(facts)
        )
        message = vision_prompt(path)
        message[0]["content"][0]["text"] = (
            f"Look at the chart and answer these questions:\n{questions}\n"
            "Answer each question on its own numbered line."
        )
        try:
            response, _attempts = invoke_with_retry(llm, message, state)
            correct, per_fact = grade_facts(response.content or "", facts)
            results[f"p5_chart_{name}_facts"] = correct
            results[f"p5_chart_{name}_pass"] = correct >= 2
            if correct < 3:
                print(f"      P5 chart {name}: {per_fact}")
        except Exception as e:
            print(f"      P5 chart {name} failed: {type(e).__name__}: {str(e)[:160]}")
            results[f"p5_chart_{name}_facts"] = 0
            results[f"p5_chart_{name}_pass"] = False
    results["p5_pass"] = bool(
        results.get("p5_chart_a_pass") and results.get("p5_chart_b_pass")
    )

    # P7: does a large (3x) render of chart A get accepted?
    large = path_a.replace(".png", "_large.png")
    if not os.path.exists(large):
        from utils.llm_image_explanation import ChartImageSaver
        import plotly.graph_objects as go
        import pandas as pd
        t = pd.date_range("2022-12-02 14:00:00", periods=19, freq="90s")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t, y=[100 + i * 100 for i in range(19)], name="VGR"))
        ChartImageSaver(scale=3).save_chart(fig, large)
    message = vision_prompt(large)
    message[0]["content"][0]["text"] = "Reply with the single word OK."
    try:
        response, _attempts = invoke_with_retry(llm, message, state)
        accepted = bool(strip_reasoning(response.content or "")[0].strip())
    except Exception as e:
        print(f"      large image rejected: {type(e).__name__}: {str(e)[:160]}")
        accepted = False
    results["large_image_bytes"] = os.path.getsize(large)
    results["large_image_accepted"] = accepted
    results["small_image_bytes"] = os.path.getsize(path_a)
    return results


def check_p6(llm, state):
    """Native tool calling to a dummy tool, 3/3."""
    bound = llm.bind_tools([DUMMY_TOOL])
    passed = 0
    for prompt, expected in zip(P6_PROMPTS, P6_EXPECTED):
        try:
            response, _attempts = invoke_with_retry(
                bound, [{"role": "user", "content": prompt}], state
            )
            calls = getattr(response, "tool_calls", None) or []
            ok = False
            for call in calls:
                if call.get("name") != "report_temperature":
                    continue
                args = call.get("args", {})
                celsius = args.get("celsius")
                if celsius is not None and abs(float(celsius) - expected) < 0.01:
                    ok = True
            passed += ok
            if not ok:
                print(f"      P6 bad tool call for {expected}: {calls}")
        except Exception as e:
            print(f"      P6 error: {type(e).__name__}: {str(e)[:160]}")
    return {"p6_pass_count": passed, "p6_pass": passed == len(P6_PROMPTS)}


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def _warm_imports():
    """Import the agent modules once, before select_model() pins a model.

    Importing utils.neo4j_connection re-runs load_dotenv(override=True),
    which would otherwise clobber CHAT_MODEL back to the .env value if it
    first happened mid-run. Doing all source imports up front means every
    later os.getenv read resolves to the harness-selected model.
    """
    import agents.retriever_agent  # noqa: F401
    import agents.monitoring_agent  # noqa: F401
    import agents.analytics_agent  # noqa: F401
    import agents.integrated_agent  # noqa: F401


def run_model(entry, defaults, charts_dir):
    """Run P1-P7 for one model entry from models.yaml."""
    model_id = entry["model"]
    print(f"\n=== {entry['id']} ({model_id}) ===")

    _warm_imports()
    env.select_model(model_id, env.load_models_config()["endpoint"], defaults)
    llm = get_llm_instance(model_name=model_id)

    state = {"latencies": [], "http_429_seen": False}
    record = {"id": entry["id"], "model": model_id}

    # P1 (+P7 basics)
    try:
        record.update(check_p1_p7_basics(llm, state))
    except Exception as e:
        print(f"      P1 FAILED: {type(e).__name__}: {str(e)[:200]}")
        record.update({"p1_pass": False})
        record["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        return record, state

    # P2: exact _llm_classify_query prompt, 5/5 parseable JSON
    try:
        template = capture_classification_prompt()
        record.update(check_p2(llm, template, state))
    except Exception as e:
        print(f"      P2 error: {type(e).__name__}: {str(e)[:160]}")
        record.update({"p2_pass_count": 0, "p2_pass": False})

    # P3: real Cypher tool on the uc1 graph
    try:
        record.update(check_p3(state))
    except Exception as e:
        print(f"      P3 error: {type(e).__name__}: {str(e)[:160]}")
        record.update({"p3_pass_count": 0, "p3_pass": False})

    # P4/P5/P7 image checks
    path_a, path_b = build_reference_charts(charts_dir)
    try:
        record.update(check_p4_p5_p7_image(llm, path_a, path_b, state))
    except Exception as e:
        print(f"      P4/P5 error: {type(e).__name__}: {str(e)[:160]}")
        record.update({"p4_pass": False, "p5_pass": False})

    # P6: native tool calling
    try:
        record.update(check_p6(llm, state))
    except Exception as e:
        print(f"      P6 error: {type(e).__name__}: {str(e)[:160]}")
        record.update({"p6_pass_count": 0, "p6_pass": False})

    # P7 summary
    record["mean_latency_s"] = mean(state["latencies"])
    record["http_429_seen"] = state["http_429_seen"]
    return record, state


def apply_inclusion_rules(record):
    """Spec §12 inclusion rules -> flags in the capability table."""
    record["excluded_entirely"] = not record.get("p1_pass", False)
    # Fails P4 or P5 -> excluded from the image-grounded tiers/scenarios
    record["excluded_vision_scenarios"] = not (
        record.get("p4_pass", False) and record.get("p5_pass", False)
    )
    # Fails P6 -> cannot be the RQ2 single-agent baseline model
    record["rq2_eligible"] = bool(record.get("p6_pass", False))


CSV_COLUMNS = [
    "id", "model",
    "p1_pass", "p1_latency_s",
    "p2_pass", "p2_pass_count",
    "p3_pass", "p3_pass_count",
    "p4_pass",
    "p5_pass", "p5_chart_a_facts", "p5_chart_b_facts",
    "p6_pass", "p6_pass_count",
    "usage_present", "reasoning_chars", "finish_reason",
    "mean_latency_s", "http_429_seen",
    "small_image_bytes", "large_image_bytes", "large_image_accepted",
    "excluded_entirely", "excluded_vision_scenarios", "rq2_eligible",
    "error",
]


def write_outputs(records, out_dir):
    """Write model_capabilities.csv and .tex (spec §12 output)."""
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, "model_capabilities.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow(record)

    tex_path = os.path.join(out_dir, "model_capabilities.tex")
    with open(tex_path, "w") as f:
        f.write("\\begin{tabular}{llccccccc}\n")
        f.write("\\toprule\n")
        f.write("ID & Model & P1 & P2 & P3 & P4 & P5 & P6 & RQ2-elig. \\\\\n")
        f.write("\\midrule\n")
        for r in records:
            cells = [
                r["id"],
                r["model"].replace("_", "\\_"),
                _tex_bool(r.get("p1_pass")),
                f"{r.get('p2_pass_count', 0)}/5",
                f"{r.get('p3_pass_count', 0)}/3",
                _tex_bool(r.get("p4_pass")),
                f"{r.get('p5_chart_a_facts', 0)}/{r.get('p5_chart_b_facts', 0)}",
                f"{r.get('p6_pass_count', 0)}/3",
                _tex_bool(r.get("rq2_eligible")),
            ]
            f.write(" & ".join(cells) + " \\\\\n")
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")

    return csv_path, tex_path


def _tex_bool(value):
    if value is None:
        return "--"
    return "yes" if value else "no"


def print_summary(records):
    print("\nSmoke test summary")
    print("=" * 78)
    header = f"{'ID':<12}{'P1':<5}{'P2':<6}{'P3':<6}{'P4':<5}{'P5':<7}{'P6':<6}{'RQ2':<5}"
    print(header)
    print("-" * 78)
    for r in records:
        if r.get("error"):
            print(f"{r['id']:<12}ERROR: {r['error'][:60]}")
            continue
        print(
            f"{r['id']:<12}"
            f"{'PASS' if r.get('p1_pass') else 'FAIL':<5}"
            f"{r.get('p2_pass_count', 0)}/5{'':<2}"
            f"{r.get('p3_pass_count', 0)}/3{'':<2}"
            f"{'PASS' if r.get('p4_pass') else 'FAIL':<5}"
            f"{r.get('p5_chart_a_facts', 0)}/{r.get('p5_chart_b_facts', 0)}{'':<2}"
            f"{r.get('p6_pass_count', 0)}/3{'':<2}"
            f"{'yes' if r.get('rq2_eligible') else 'no':<5}"
        )
    print("=" * 78)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default="all",
                        help="comma-separated model ids (e.g. D2-qwen) or 'all'")
    args = parser.parse_args()

    config = env.load_models_config()
    defaults = config["defaults"]

    if args.models.strip().lower() == "all":
        selected = config["models"]
    else:
        wanted = {name.strip() for name in args.models.split(",")}
        selected = [e for e in config["models"] if e["id"] in wanted]
        missing = wanted - {e["id"] for e in selected}
        if missing:
            print(f"Unknown model ids: {sorted(missing)}. "
                  f"Available: {[e['id'] for e in config['models']]}")
            return 1

    charts_dir = env.EVAL_ROOT / "results" / "derived" / "smoke" / "charts"
    records = []
    for entry in selected:
        record, _state = run_model(entry, defaults, str(charts_dir))
        apply_inclusion_rules(record)
        records.append(record)
        print(f"    -> P1:{record.get('p1_pass')} P2:{record.get('p2_pass_count', 0)}/5 "
              f"P3:{record.get('p3_pass_count', 0)}/3 P4:{record.get('p4_pass')} "
              f"P5:{record.get('p5_chart_a_facts', 0)}/{record.get('p5_chart_b_facts', 0)} "
              f"P6:{record.get('p6_pass_count', 0)}/3")

    out_dir = env.EVAL_ROOT / "results" / "derived" / "smoke"
    csv_path, tex_path = write_outputs(records, str(out_dir))
    print_summary(records)
    print(f"\nWrote {csv_path}")
    print(f"Wrote {tex_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
