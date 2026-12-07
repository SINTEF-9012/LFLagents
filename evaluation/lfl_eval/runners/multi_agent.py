"""Multi-agent experiment runner (spec §7.5).

Builds the full multi-agent system once per config block (outside
timing), then for every run: clears per-run caches, resets the recorder,
applies the 300 s wall-clock timeout (SIGALRM, main thread) and calls
``IntegratedManufacturingAgent.query(question, source_filter)``.

Everything the run does is captured by the class-level instrumentation
installed once by the experiment driver.
"""

import signal
import time
from typing import Any, Dict, Optional

from lfl_eval.instrumentation import (RunRecorder, set_recorder,
                                      wrap_routing)


class RunTimeout(Exception):
    """Raised by the SIGALRM handler when a run exceeds its budget."""


def clear_analytics_cache(agent=None) -> None:
    """Per-run cache reset (spec §7.5 procedure).

    Clears the *run agent's* analytics instance (instance caches +
    class-level lru caches). Clearing a fresh AnalyticsAgent() would
    leave the run's own _data_cache intact and make repetitions share
    cached data.
    """
    try:
        target = getattr(agent, "analytics_agent", None)
        if target is None:
            from agents.analytics_agent import AnalyticsAgent
            target = AnalyticsAgent()
        target.clear_cache()
    except Exception as e:  # pragma: no cover - defensive
        print(f"⚠️  could not clear analytics cache: {e}")


def build_agent():
    """Fresh orchestrator for the currently selected model config."""
    from agents.integrated_agent import IntegratedManufacturingAgent
    agent = IntegratedManufacturingAgent()
    # Instance-level routing capture (spec §10 routing)
    wrap_routing(agent)
    return agent


def _run_with_alarm(agent, question, recorder, timeout_s: int) -> Dict[str, Any]:
    """The actual query, wrapped in the wall-clock timeout."""
    response, timeout, exception = "", False, None

    def _on_alarm(signum, frame):
        raise RunTimeout()

    old_handler = signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(timeout_s)
    try:
        response = agent.query(question["question"],
                               source_filter=question.get("source_filter"))
        if not isinstance(response, str):
            response = str(response)
    except RunTimeout:
        timeout = True
    except Exception as e:
        exception = e
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
        set_recorder(None)
    return {"response": response, "timeout": timeout,
            "exception": exception}


def run_multi_agent(agent, question: dict,
                    timeout_s: int = 300) -> Dict[str, Any]:
    """Run one question through the multi-agent system.

    Returns {recorder, response, timeout, exception, latency_s}.
    """
    clear_analytics_cache(agent)
    recorder = RunRecorder(default_purpose="synthesis")
    set_recorder(recorder)
    start = time.perf_counter()
    try:
        result = _run_with_alarm(agent, question, recorder, timeout_s)
    finally:
        set_recorder(None)  # belt and braces: never leak a recorder
    result["latency_s"] = time.perf_counter() - start
    # SIGALRM only interrupts Python bytecode: raised inside a C-level
    # HTTP read it lands late, and broad except-Exception handlers in
    # src can swallow RunTimeout entirely (seen live: a run overran the
    # cap by 25 s with timeout=False). If the wall clock exceeded the
    # cap, the run IS a timeout regardless of whether the exception
    # reached us.
    if not result["timeout"] and result["latency_s"] >= timeout_s:
        result["timeout"] = True
    result["recorder"] = recorder
    return result
