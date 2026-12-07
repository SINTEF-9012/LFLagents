"""Single-agent baseline runner (spec §7.4).

A fair ReAct-style baseline: ONE LLM with native OpenAI tool calling,
given six tools that wrap the *same* underlying functions the
multi-agent system uses (vector index, Cypher QA, SINDIT DT platform,
time-series store, analytics, chart explanation). No orchestration,
no routing classifier, no per-agent prompts.

Because the tools call the instrumented source functions, the same
§9 stage checks apply; the route stage is evaluated from the capability
groups the tool calls cover.

The system prompt below is deliberately neutral (no routing hints, no
per-scenario instructions) and includes the factory context the
multi-agent synthesis prompt carries, so the only difference between
the architectures is the orchestration itself. Kept verbatim in this
file for the thesis appendix.
"""

import json
import signal
import time
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

from lfl_eval import env

env.setup()

from langchain_core.messages import (HumanMessage, SystemMessage,  # noqa: E402
                                     ToolMessage)

from lfl_eval.instrumentation import (RunRecorder, current_recorder,  # noqa: E402
                                      set_recorder)
from lfl_eval.runners.multi_agent import RunTimeout, clear_analytics_cache  # noqa: E402

MAX_STEPS = 10          # spec §7.4: at most 10 steps, else failure_type=step_limit
MAX_INVALID_CALLS = 5   # give up after 5 unrecoverable tool-call errors
TOOL_RESULT_CHARS = 6000

# ---------------------------------------------------------------------------
# Neutral system prompt (spec §7.4 — kept verbatim for the thesis appendix)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are an assistant that answers questions about a manufacturing digital
twin pilot factory (the SINTO/SINDIT demonstrator). The factory models a
vacuum gripper robot (VGR) that picks workpieces from a conveyor belt, a
high-bay warehouse (HBW) that stores and supplies them, and a storage lift
(SSL/SLD) transporting parts between them. Sensors on the platform
include the conveyor motor (MPO), the light barrier at the inlet (DSI),
the light barrier at the outlet (DSO) and the environmental sensor (SSC,
temperature/humidity). Technical documentation, a knowledge graph of the
plant topology and historical time-series data are available through the
tools listed below.

Answer the user's question using the tools. Call tools as needed before
answering; do not invent data. If the question mentions a time range,
load that exact range. Give a complete, specific final answer that cites
the concrete values you found (component names, measurements, numbers).
When the question asks for an assessment, also state what you would
recommend doing next.

Available tools:
- search_documentation: full-text search in the technical documentation.
- query_knowledge_graph: answer questions from the plant knowledge graph.
- get_dt_state: current states and values from the live digital twin.
- load_timeseries: load historical sensor data for one component between
  two ISO timestamps (omit start/end to parse the range from the question).
- analyse_timeseries: compute summary metrics for a loaded component.
- explain_chart: render the loaded series as a chart and analyse the image.
"""

# ---------------------------------------------------------------------------
# Tool schemas (OpenAI function-calling format)
# ---------------------------------------------------------------------------

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "search_documentation",
            "description": "Full-text search over the factory's technical "
                           "documentation snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string",
                                 "description": "Search query or question."},
                    "source_filter": {"type": "string", "enum": ["uc1", "uc2"],
                                      "description": "Documentation "
                                                     "collection (default uc1)."},
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_knowledge_graph",
            "description": "Answer a question from the factory knowledge "
                           "graph (components, sensors, connections).",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string",
                                 "description": "Question for the graph."},
                    "source_filter": {"type": "string", "enum": ["uc1", "uc2"],
                                      "description": "Graph collection "
                                                     "(default uc1)."},
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_dt_state",
            "description": "Retrieve current states and values from the live "
                           "digital twin (SINDIT DT platform).",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string",
                                 "description": "What to look up, e.g. "
                                                 "'current state of the VGR'."},
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_timeseries",
            "description": "Load historical time-series data for one "
                           "component (e.g. VGR, HBW, SLD, ENVIRONMENTAL) "
                           "between two ISO timestamps.",
            "parameters": {
                "type": "object",
                "properties": {
                    "component": {"type": "string",
                                  "description": "Component name, e.g. VGR."},
                    "start": {"type": "string",
                              "description": "ISO timestamp, e.g. "
                                             "2022-12-02T14:00:00 "
                                             "(omit to parse from question)."},
                    "end": {"type": "string",
                            "description": "ISO timestamp (omit to parse "
                                           "from question)."},
                },
                "required": ["component"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyse_timeseries",
            "description": "Compute summary metrics (active minutes, "
                           "cycle counts, ...) for a loaded component.",
            "parameters": {
                "type": "object",
                "properties": {
                    "component": {"type": "string",
                                  "description": "Component to analyse."},
                },
                "required": ["component"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explain_chart",
            "description": "Render the loaded series of a component as a "
                           "chart and analyse the image, returning a "
                           "written process explanation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "component": {"type": "string",
                                  "description": "Component to visualise."},
                    "start": {"type": "string",
                              "description": "ISO timestamp (optional)."},
                    "end": {"type": "string",
                            "description": "ISO timestamp (optional)."},
                    "question": {"type": "string",
                                 "description": "Optional focus for the "
                                                "analysis."},
                },
                "required": ["component"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Tool implementations: thin wrappers over the same source functions the
# multi-agent system uses, so both architectures run identical backends.
# ---------------------------------------------------------------------------

class BaselineToolkit:
    """Holds the shared tools for one run (built per run, outside timing)."""

    def __init__(self, question_text: str, source_filter: str = "uc1"):
        from agents.analytics_agent import AnalyticsAgent
        from agents.monitoring_agent import SINDITDataTool
        from agents.retriever_agent import Neo4jCypherTool, Neo4jVectorTool

        self.question_text = question_text
        self.source_filter = source_filter or "uc1"
        self.vector_tool = Neo4jVectorTool()
        self.cypher_tool = Neo4jCypherTool()
        self.dt_tool = SINDITDataTool()
        self.analytics = AnalyticsAgent()

    # -- helpers ---------------------------------------------------------

    def _resolve_range(self, start: Optional[str],
                       end: Optional[str]) -> Optional[Tuple[datetime, datetime]]:
        if start and end:
            try:
                return (datetime.fromisoformat(start),
                        datetime.fromisoformat(end))
            except ValueError:
                return None
        # Omitted -> parse from the question (same parser the multi-agent
        # system routes through; records an honest time_parse tool call)
        return self.analytics.parse_time_range_from_query(self.question_text)

    def _load(self, component: str, start: Optional[str],
              end: Optional[str]) -> Tuple[Optional[Any], Optional[Tuple]]:
        time_range = self._resolve_range(start, end)
        if time_range is None:
            return None, None
        data = self.analytics.load_component_data([component],
                                                  time_range=time_range)
        df = data.get(component)
        if df is None or getattr(df, "empty", True):
            return None, time_range
        return df, time_range

    @staticmethod
    def _df_summary(component: str, df, time_range) -> str:
        summary = {
            "component": component,
            "rows": int(len(df)),
            "columns": [str(c) for c in list(df.columns)[:20]],
        }
        try:
            index = df.index
            summary["time_from"] = str(index.min())
            summary["time_to"] = str(index.max())
        except Exception:
            pass
        numeric = df.select_dtypes("number")
        stats = {}
        for column in list(numeric.columns)[:10]:
            series = numeric[column]
            stats[str(column)] = {
                "mean": round(float(series.mean()), 3),
                "min": round(float(series.min()), 3),
                "max": round(float(series.max()), 3),
            }
        if stats:
            summary["stats"] = stats
        return json.dumps(summary, default=str)

    # -- the six tool functions -------------------------------------------

    def search_documentation(self, question: str,
                             source_filter: str = None) -> str:
        return self.vector_tool._run(question,
                                     source_filter or self.source_filter)

    def query_knowledge_graph(self, question: str,
                              source_filter: str = None) -> str:
        return self.cypher_tool._run(question,
                                     source_filter or self.source_filter)

    def get_dt_state(self, question: str) -> str:
        result = self.dt_tool._run(question)
        return json.dumps(result, default=str)

    def load_timeseries(self, component: str, start: str = None,
                       end: str = None) -> str:
        df, time_range = self._load(component, start, end)
        if df is None:
            if time_range is None:
                return json.dumps(
                    {"error": "no start/end given and no time range could "
                              "be parsed from the question"})
            return json.dumps(
                {"error": f"no data found for component '{component}' "
                          f"in the requested time range"})
        return self._df_summary(component, df, time_range)

    def analyse_timeseries(self, component: str) -> str:
        metrics = self.analytics.get_component_metrics(component)
        if not metrics:
            return json.dumps(
                {"error": f"no metrics available for '{component}' — "
                          f"call load_timeseries first"})
        return json.dumps(metrics, default=str)

    def explain_chart(self, component: str, start: str = None,
                      end: str = None, question: str = None) -> str:
        from utils.llm_image_explanation import \
            generate_comprehensive_process_explanation
        df, time_range = self._load(component, start, end)
        if df is None:
            return json.dumps(
                {"error": f"no data found for component '{component}' — "
                          f"call load_timeseries first"})
        chart_path = self.analytics._save_chart_for_llm(
            component, df, time_range=time_range)
        if not chart_path:
            return json.dumps({"error": "chart could not be rendered"})
        data_summary = self.analytics.generate_data_summary(
            component, df, time_range)
        return generate_comprehensive_process_explanation(
            chart_path, data_summary, custom_prompt=question)

    def dispatch(self, name: str, args: Dict[str, Any],
                 ) -> Tuple[str, bool]:
        """Execute one tool call. Returns (result, valid_call)."""
        handlers = {
            "search_documentation": self.search_documentation,
            "query_knowledge_graph": self.query_knowledge_graph,
            "get_dt_state": self.get_dt_state,
            "load_timeseries": self.load_timeseries,
            "analyse_timeseries": self.analyse_timeseries,
            "explain_chart": self.explain_chart,
        }
        handler = handlers.get(name)
        if handler is None:
            return (f"Error: unknown tool '{name}'. Available tools: "
                    f"{', '.join(handlers)}", False)
        args = args or {}
        try:
            result = handler(**args)
            return (str(result)[:TOOL_RESULT_CHARS], True)
        except TypeError as e:
            return (f"Error: invalid arguments for '{name}': {e}", False)
        except Exception as e:
            return (f"Error while running '{name}': "
                    f"{type(e).__name__}: {e}", False)


# ---------------------------------------------------------------------------
# The run loop
# ---------------------------------------------------------------------------

def run_single_agent(question: dict, timeout_s: int = 300) -> Dict[str, Any]:
    """Run one question through the native tool-calling baseline.

    Returns {recorder, response, timeout, exception, latency_s,
    n_invalid_tool_calls, step_limit}.
    """
    from utils.llm_config import get_llm_instance

    clear_analytics_cache()
    toolkit = BaselineToolkit(question["question"],
                              question.get("source_filter"))
    recorder = RunRecorder(default_purpose="agent_step")
    set_recorder(recorder)

    llm = get_llm_instance().bind_tools(TOOL_SPECS)
    messages = [SystemMessage(content=SYSTEM_PROMPT),
               HumanMessage(content=question["question"])]

    response, timeout, exception = "", False, None
    n_invalid, step_limit_hit = 0, False
    last_content = ""

    def _on_alarm(signum, frame):
        raise RunTimeout()

    start = time.perf_counter()
    old_handler = signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(timeout_s)
    try:
        for _step in range(MAX_STEPS):
            ai = llm.invoke(messages)
            messages.append(ai)
            content = getattr(ai, "content", "") or ""
            if content.strip():
                last_content = content
            tool_calls = getattr(ai, "tool_calls", None) or []
            if not tool_calls:
                response = content
                break
            for tc in tool_calls:
                name = tc.get("name", "")
                # Record the OUTER baseline tool call: the route stage is
                # evaluated from the capability groups the six baseline
                # tools cover, and the log must show which tools the
                # model actually chose (the inner source functions are
                # recorded by their own wrappers).
                rec = current_recorder()
                t0 = time.perf_counter()
                result, valid = toolkit.dispatch(name, tc.get("args") or {})
                if rec is not None:
                    rec.record_tool(
                        tool=name, service="baseline_tool",
                        status="success" if valid else "error",
                        attempt=1,
                        duration=time.perf_counter() - t0,
                        result_size=len(result),
                        error_type=None if valid else "invalid_tool_call",
                        error_msg=None if valid else str(result)[:300],
                    )
                if not valid:
                    n_invalid += 1
                    # spec M08: an error-recovery turn counts as a retry
                    recorder.n_retries += 1
                messages.append(ToolMessage(
                    content=str(result)[:TOOL_RESULT_CHARS],
                    tool_call_id=tc.get("id") or tc.get("name") or "call"))
            if n_invalid >= MAX_INVALID_CALLS:
                break
        else:
            # loop exhausted MAX_STEPS without a final answer
            step_limit_hit = True
            response = last_content
    except RunTimeout:
        timeout = True
        response = last_content
    except Exception as e:
        exception = e
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
        set_recorder(None)

    latency = time.perf_counter() - start
    # Same as the multi-agent runner: a swallowed RunTimeout (broad
    # except handlers, C-level blocking) must not mask a wall-clock
    # overrun of the cap.
    if not timeout and latency >= timeout_s:
        timeout = True

    return {
        "recorder": recorder,
        "response": response,
        "timeout": timeout,
        "exception": exception,
        "latency_s": latency,
        "n_invalid_tool_calls": n_invalid,
        "step_limit": step_limit_hit,
    }
