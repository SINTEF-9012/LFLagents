"""Offline tests for the runners' timeout bookkeeping."""

from types import SimpleNamespace

from lfl_eval.runners.multi_agent import run_multi_agent


def test_wall_clock_overrun_is_recorded_as_timeout():
    """A swallowed RunTimeout (broad except handlers in src, C-level
    blocking in an HTTP read) must not mask a wall-clock overrun of the
    cap: the run IS a timeout even if the exception never reached the
    runner (live-found: a run overran the cap by 25 s with
    timeout=False).
    """
    agent = SimpleNamespace(
        query=lambda q, source_filter=None: "answer text",
        analytics_agent=SimpleNamespace(clear_cache=lambda: None),
    )
    question = {"question": "q", "source_filter": None}
    # timeout_s=0: the alarm never fires, but any measured latency
    # exceeds the cap -> the wall-clock check must flag the timeout
    result = run_multi_agent(agent, question, timeout_s=0)
    assert result["timeout"] is True
    assert result["response"] == "answer text"
    assert result["exception"] is None
