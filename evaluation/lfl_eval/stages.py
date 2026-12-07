"""Stage evaluation for experiment runs (spec §9, §10, §11 V-04).

Turns the raw evidence collected by ``instrumentation.RunRecorder`` into
the per-run ``stages`` list, ``outcome`` block and ``derived`` block of
the §10 log schema. Pure evaluation — no I/O beyond reading the reference
chart manifest and the grounding checklist.

Stage statuses (spec §9):
  success    evidence present and meets the success criterion
  fail       evidence present but wrong, or expected and absent with no
             earlier failure to explain the absence
  skipped    expected but never reached (an earlier expected stage failed)
  not_expected  the stage has evidence but was not in expected_stages

Synthesis artefact check: the response must mention at least one
``expected_components`` / ``expected_assets`` keyword (case-insensitive).
"""

import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from lfl_eval import env

# Canonical stage order (spec §9): used for the skipped-stage rule.
STAGE_ORDER = [
    "route", "doc_vector", "doc_cypher", "dt_access", "time_parse",
    "ts_load", "ts_analyse", "chart_render", "vision_analysis",
    "synthesise", "recommend",
]

RECOMMEND_RE = re.compile(r"(?i)recommend|suggest|next step|action")

# Capability groups for the single-agent route check (spec §9 "route",
# baseline): which baseline tool names cover which agent capability.
TOOL_CAPABILITY = {
    "search_documentation": "RetrieverAgent",
    "query_knowledge_graph": "RetrieverAgent",
    "get_dt_state": "MonitoringAgent",
    "load_timeseries": "AnalyticsAgent",
    "analyse_timeseries": "AnalyticsAgent",
    "explain_chart": "AnalyticsAgent",
}


def _to_dt(value) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------------------
# Per-stage evidence extraction
# ---------------------------------------------------------------------------

def _tool_calls(recorder, tool: str) -> List[Dict[str, Any]]:
    return [t for t in recorder.tool_calls if t["tool"] == tool]


def _sindit_calls(recorder) -> List[Dict[str, Any]]:
    return [t for t in recorder.tool_calls
            if t["tool"].startswith("sindit_")]


def _asset_fetched(recorder, expected_assets: List[str]) -> bool:
    """True if a *successful* sindit_get fetched one of the expected assets.

    The simulator legitimately returns empty bodies for some assets, so an
    empty/error fetch of a non-expected asset must not decide the stage —
    only a success call for the expected asset counts.
    """
    expected = {a.lower() for a in (expected_assets or [])}
    for call in _tool_calls(recorder, "sindit_get:kg/node"):
        if call.get("status") != "success":
            continue
        uri = (call.get("output") or {}).get("uri")
        if uri and uri.lower() in expected:
            return True
    # Fallback: substring match on successful sindit_get records
    if expected:
        uris = [(c.get("output") or {}).get("uri", "") or ""
                for c in recorder.tool_calls
                if c["tool"].startswith("sindit_get:")
                and c.get("status") == "success"]
        return any(any(a in (uri or "") for a in expected) for uri in uris)
    return False


def _eval_route(question, recorder, architecture: str) -> Optional[bool]:
    expected = set(question.get("expected_agents") or [])
    if architecture == "single_agent":
        # Baseline: tool calls must cover the expected capability groups
        groups = {TOOL_CAPABILITY.get(t["tool"])
                  for t in recorder.tool_calls} - {None}
        return expected.issubset(groups)
    routed = set(recorder.routing.get("routed_agents") or [])
    if not routed:
        return None  # routing never ran (e.g. exception before classify)
    return expected.issubset(routed)


def _eval_doc_vector(recorder) -> Optional[bool]:
    calls = _tool_calls(recorder, "vector_search")
    if not calls:
        return None
    return any(c["status"] == "success" for c in calls)


def _eval_doc_cypher(recorder) -> Optional[bool]:
    calls = _tool_calls(recorder, "cypher_qa")
    if not calls:
        return None
    return any(c["status"] == "success" for c in calls)


def _eval_dt_access(question, recorder) -> Optional[bool]:
    calls = _sindit_calls(recorder)
    if not calls:
        return None
    # Only the EXPECTED asset's fetch decides the stage: the simulator
    # legitimately returns empty bodies for some assets, and an empty or
    # failed fetch of a non-expected asset must not fail it.
    expected_assets = question.get("expected_assets") or []
    if expected_assets:
        return _asset_fetched(recorder, expected_assets)
    return any(c["status"] == "success" for c in calls)


def _eval_time_parse(question, recorder) -> Optional[bool]:
    # Candidate parsed ranges: the time_parse tool itself, or the range
    # actually loaded by ts_load (the single-agent baseline passes
    # explicit start/end to load_timeseries instead of calling the parser)
    calls = _tool_calls(recorder, "time_parse") + \
        _tool_calls(recorder, "ts_load")
    if not calls:
        return None
    best = None
    for call in calls:
        out = call.get("output") or {}
        start = _to_dt(out.get("start"))
        end = _to_dt(out.get("end"))
        if start is None or end is None:
            continue
        ok_window = (datetime(2022, 12, 1) <= start
                     and end <= datetime(2023, 1, 1))
        expected = question.get("time_range")
        ok_expected = True
        if expected and len(expected) == 2:
            exp_start = _to_dt(expected[0])
            exp_end = _to_dt(expected[1])
            if exp_start and exp_end:
                tol = timedelta(minutes=1)  # spec §9: within ±1 min
                ok_expected = (abs(start - exp_start) <= tol
                               and abs(end - exp_end) <= tol)
        best = (ok_window and ok_expected) if best is None \
            else (best or (ok_window and ok_expected))
    return best


def _eval_ts_load(question, recorder) -> Optional[bool]:
    calls = _tool_calls(recorder, "ts_load")
    if not calls:
        return None
    if not any(c["status"] == "success" for c in calls):
        return False
    expected = set(question.get("expected_components") or [])
    if not expected:
        return True
    loaded = set()
    for call in calls:
        loaded.update((call.get("output") or {}).get("components") or [])
    return expected.issubset(loaded)


def _eval_ts_analyse(recorder) -> Optional[bool]:
    calls = _tool_calls(recorder, "ts_analyse")
    if not calls:
        return None
    return any(c["status"] == "success" for c in calls)


def _eval_chart_render(question, recorder, chart_manifest: dict) -> Optional[bool]:
    calls = _tool_calls(recorder, "chart_render")
    if not calls:
        return None
    if not any(c["status"] == "success" for c in calls):
        return False
    chart_ref = question.get("chart_ref")
    if not chart_ref:
        return True
    expected_sha = (chart_manifest.get(chart_ref) or {}).get("sha1")
    if not expected_sha:
        return None  # manifest entry missing -> cannot verify (not a fail)
    return any((c.get("output") or {}).get("sha1") == expected_sha
               for c in calls)


def _eval_vision_analysis(recorder) -> Optional[bool]:
    llm_calls = [c for c in recorder.llm_calls
                 if c.get("purpose") == "vision_analysis"]
    if not llm_calls:
        return None
    return any(c.get("http_status") == 200
               and c.get("finish_reason") != "length"
               and not c.get("content_empty")
               and not c.get("error_type")
               for c in llm_calls)


def _eval_synthesise(question, recorder, response: str,
                     response_clean: str) -> Optional[bool]:
    if not (response_clean or "").strip():
        return False
    if recorder.context_errors:
        return False  # a swallowed error means the context is broken (V-07)
    keywords = _artefact_keywords(question)
    if not keywords:
        return True  # nothing specific expected (e.g. S1 doc question)
    lowered = response_clean.lower()
    return any(k in lowered for k in keywords)


def _eval_recommend(response_clean: str) -> Optional[bool]:
    if not (response_clean or "").strip():
        return False
    return bool(RECOMMEND_RE.search(response_clean))


def _artefact_keywords(question) -> List[str]:
    """Keywords whose presence in the answer counts as mentioning an
    artefact (spec §9 synthesise): components, asset keys, metric nouns."""
    keywords = set()
    for component in question.get("expected_components") or []:
        keywords.add(str(component).lower())
    for asset in question.get("expected_assets") or []:
        # http://sindit.sintef.no/2.0#vgr -> "vgr"
        key = asset.rsplit("#", 1)[-1].rsplit("/", 1)[-1].lower()
        if key:
            keywords.add(key)
    keywords.update(["vacuum gripper", "high bay", "storage lift",
                     "position", "temperature", "humidity", "active minutes",
                     "cycle"])
    return sorted(keywords)


# ---------------------------------------------------------------------------
# Grounding check (spec §11 V-04)
# ---------------------------------------------------------------------------

def _fact_keywords(fact: str) -> List[str]:
    """Distinctive tokens of a checklist fact: numbers and words >= 4 chars."""
    tokens = re.findall(r"[a-zA-Z0-9°]+", fact.lower())
    return [t for t in tokens if len(t) >= 4 or t.isdigit()]


def grounding_hits(question, recorder, checklist: List[dict]) -> List[dict]:
    """One entry per fact: hit=True if the vision output mentions it.

    Heuristic keyword match (>= 2 distinct fact keywords present in the
    concatenated vision-analysis output). The checklist facts are short,
    so this approximates the V-04 human-verified grounding check.
    """
    chart_ref = question.get("chart_ref")
    if not chart_ref or not recorder.vision_outputs:
        return []
    facts = []
    for entry in checklist:
        if entry.get("chart_ref") == chart_ref:
            facts = entry.get("facts") or []
            break
    if not facts:
        return []
    vision_text = " ".join(recorder.vision_outputs).lower()
    hits = []
    for fact in facts:
        keywords = set(_fact_keywords(fact))
        if not keywords:
            continue
        matched = sum(1 for k in keywords if k in vision_text)
        hits.append({
            "fact": fact,
            "hit": matched >= 2 or (matched >= 1 and len(keywords) == 1),
            "matched": matched,
            "total": len(keywords),
        })
    return hits


# ---------------------------------------------------------------------------
# Stage evaluation
# ---------------------------------------------------------------------------

def evaluate_stages(question, recorder, response: str,
                    architecture: str = "multi_agent",
                    chart_manifest: Optional[dict] = None,
                    checklist: Optional[List[dict]] = None,
                    response_clean: Optional[str] = None,
                    n_invalid_tool_calls: int = 0,
                    timeout: bool = False,
                    step_limit: bool = False,
                    exception: Optional[Exception] = None) -> Dict[str, Any]:
    """Build the stages list + failure_type for one run (spec §9/§10).

    Returns {"stages": [...], "failure_type": str|None}.
    """
    chart_manifest = chart_manifest if chart_manifest is not None \
        else load_chart_manifest()
    checklist = checklist if checklist is not None else load_checklist()
    if response_clean is None:
        response_clean = response or ""

    checks = {
        "route": lambda: _eval_route(question, recorder, architecture),
        "doc_vector": lambda: _eval_doc_vector(recorder),
        "doc_cypher": lambda: _eval_doc_cypher(recorder),
        "dt_access": lambda: _eval_dt_access(question, recorder),
        "time_parse": lambda: _eval_time_parse(question, recorder),
        "ts_load": lambda: _eval_ts_load(question, recorder),
        "ts_analyse": lambda: _eval_ts_analyse(recorder),
        "chart_render": lambda: _eval_chart_render(
            question, recorder, chart_manifest),
        "vision_analysis": lambda: _eval_vision_analysis(recorder),
        "synthesise": lambda: _eval_synthesise(
            question, recorder, response, response_clean),
        "recommend": lambda: _eval_recommend(response_clean),
    }

    expected = list(question.get("expected_stages") or [])
    # The route stage is implicit for the single-agent baseline: its
    # "routing" is the first tool calls covering capability groups, which
    # the tool-call evidence already shows.
    if architecture == "single_agent" and "route" not in expected \
            and expected:
        expected = ["route"] + expected

    results: Dict[str, Optional[bool]] = {}
    for stage in STAGE_ORDER:
        if stage in expected or stage in ("route", "synthesise", "recommend"):
            results[stage] = checks[stage]()

    stages = []
    earlier_failed = False
    for stage in STAGE_ORDER:
        if stage not in results:
            continue
        value = results[stage]
        if stage not in expected:
            status = "not_expected"
        elif value is True:
            status = "success"
        elif value is False:
            status = "fail"
        elif earlier_failed:
            status = "skipped"
        else:
            # expected, no evidence, nothing failed before it -> fail
            status = "fail"
        if stage in expected and status in ("fail", "skipped"):
            earlier_failed = True
        stages.append({"stage": stage,
                       "expected": stage in expected,
                       "status": status})

    failure_type = classify_failure(
        question, recorder, stages, expected,
        n_invalid_tool_calls=n_invalid_tool_calls,
        timeout=timeout, step_limit=step_limit, exception=exception)

    grounding = grounding_hits(question, recorder, checklist)
    return {"stages": stages, "failure_type": failure_type,
            "grounding": grounding}


def classify_failure(question, recorder, stages: List[dict],
                     expected: List[str],
                     timeout: bool = False,
                     exception: Optional[Exception] = None,
                     n_invalid_tool_calls: int = 0,
                     step_limit: bool = False,
                     **kwargs) -> Optional[str]:
    """failure_type for a run; None when the run completed (spec §10).

    "Completed" mirrors run_experiment.build_record: no timeout, no
    exception and every expected stage succeeded. A run can complete
    even though an individual tool call errored and was recovered from
    (single-agent baseline: one invalid tool call, then a correct one);
    that recovery is captured by n_retries (M08), not by a failure type.

    Priority for incomplete runs (spec §10): timeout, rate_limited,
    service_unavailable, truncated_by_reasoning, llm_parse_error,
    routing_error, tool_error, empty_result, step_limit, exception."""
    if not timeout and exception is None and all(
            s["status"] == "success" for s in stages if s["expected"]):
        return None
    if timeout:
        return "timeout"
    llm = recorder.llm_calls
    final_errors = [c for c in llm if c.get("error_type")]
    if any((c.get("http_status") == 429) for c in final_errors):
        return "rate_limited"
    if any((c.get("http_status") == 503) for c in final_errors):
        return "service_unavailable"
    if any(c.get("finish_reason") == "length" and c.get("content_empty")
           for c in llm):
        return "truncated_by_reasoning"
    if any(c.get("purpose") == "classify" and c.get("error_type")
           for c in llm):
        return "llm_parse_error"
    status_of = {s["stage"]: s["status"] for s in stages}
    if status_of.get("route") == "fail":
        return "routing_error"
    if any(t["status"] == "error" for t in recorder.tool_calls):
        return "tool_error"
    if any(t["status"] == "empty" for t in recorder.tool_calls):
        return "empty_result"
    if step_limit:
        return "step_limit"
    if exception is not None:
        return "exception"
    failed = [s["stage"] for s in stages
              if s["status"] == "fail" and s["expected"]]
    if failed:
        return "empty_result"
    return None


# ---------------------------------------------------------------------------
# Derived block (spec §10)
# ---------------------------------------------------------------------------

def derived_block(recorder, response: str, grounding: List[dict],
                  latency_total_s: float) -> Dict[str, Any]:
    tokens = {"prompt": 0, "completion": 0, "reasoning": 0}
    for call in recorder.llm_calls:
        tokens["prompt"] += call.get("prompt_tokens") or 0
        tokens["completion"] += call.get("completion_tokens") or 0
        tokens["reasoning"] += call.get("reasoning_tokens") or 0
    return {
        "n_tool_calls": len(recorder.tool_calls),
        "n_llm_calls": len(recorder.llm_calls),
        "n_retries": recorder.n_retries,
        "n_fallbacks": recorder.n_fallbacks,
        "prompt_tokens": tokens["prompt"],
        "completion_tokens": tokens["completion"],
        "reasoning_tokens": tokens["reasoning"],
        "llm_time_s": round(sum(c.get("duration") or 0
                                for c in recorder.llm_calls), 3),
        "tool_sequence": [t["tool"] for t in recorder.tool_calls],
        "image_sent": any(c.get("has_image") for c in recorder.llm_calls),
        "grounding_hits": sum(1 for g in grounding if g.get("hit")),
        "latency_total_s": round(latency_total_s, 3),
    }


# ---------------------------------------------------------------------------
# Shared loaders
# ---------------------------------------------------------------------------

def load_chart_manifest() -> dict:
    path = env.REFERENCE_CHARTS_DIR / "manifest.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def load_checklist() -> List[dict]:
    path = env.QUESTIONS_DIR / "grounding_checklist.yaml"
    if not path.exists():
        return []
    import yaml
    data = yaml.safe_load(path.read_text())
    return data if isinstance(data, list) else []
