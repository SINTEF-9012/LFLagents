"""Offline tests for the run instrumentation (spec §7.3)."""

import time
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from lfl_eval import instrumentation
from lfl_eval.instrumentation import (RunRecorder, _is_dont_know,
                                      _wrap_parse_time_range,
                                      _wrap_query_get_api, _wrap_ts_load,
                                      _wrap_tool, _with_retry,
                                      no_active_mock_patches,
                                      set_recorder)


class Fake429(Exception):
    status_code = 429


# ---------------------------------------------------------------------------
# RunRecorder purpose inference
# ---------------------------------------------------------------------------

def test_cypher_purpose_sequence():
    recorder = RunRecorder(default_purpose="synthesis")
    ctx = recorder.push_context(purpose="cypher_qa")
    assert recorder.active_purpose() == "cypher_gen"
    ctx["llm_index"] = 1
    assert recorder.active_purpose() == "cypher_answer"


def test_default_purpose_when_no_context():
    assert RunRecorder().active_purpose() == "synthesis"
    assert RunRecorder(default_purpose="agent_step").active_purpose() \
        == "agent_step"


# ---------------------------------------------------------------------------
# Callback handler
# ---------------------------------------------------------------------------

def _llm_result(message):
    return SimpleNamespace(generations=[[SimpleNamespace(message=message)]])


def _usage_message():
    return AIMessage(
        content="The VGR moved 12 cycles.",
        usage_metadata={"input_tokens": 100, "output_tokens": 40,
                        "total_tokens": 140},
        response_metadata={
            "model_name": "mistralai/Mistral-Medium-3.5-128B",
            "finish_reason": "stop",
            "token_usage": {
                "prompt_tokens": 100,
                "completion_tokens": 40,
                "total_tokens": 140,
                "completion_tokens_details": {"reasoning_tokens": 25},
            },
        },
    )


def test_handler_records_usage_and_reasoning():
    handler = instrumentation._HANDLER
    recorder = RunRecorder()
    set_recorder(recorder)
    try:
        run_id = "run-1"
        handler.on_llm_start(None, ["prompt"], run_id=run_id)
        handler.on_llm_end(_llm_result(_usage_message()), run_id=run_id)
    finally:
        set_recorder(None)

    assert len(recorder.llm_calls) == 1
    call = recorder.llm_calls[0]
    assert call["purpose"] == "synthesis"
    assert call["prompt_tokens"] == 100
    assert call["completion_tokens"] == 40
    assert call["total_tokens"] == 140
    assert call["reasoning_tokens"] == 25
    assert call["finish_reason"] == "stop"
    assert call["http_status"] == 200
    assert call["content_empty"] is False
    assert call["think_leaked"] is False


def test_handler_records_error_with_http_status():
    handler = instrumentation._HANDLER
    recorder = RunRecorder()
    set_recorder(recorder)
    try:
        run_id = "run-2"
        handler.on_llm_start(None, ["prompt"], run_id=run_id)
        handler.on_llm_error(Fake429("too many requests"), run_id=run_id)
    finally:
        set_recorder(None)

    call = recorder.llm_calls[0]
    assert call["http_status"] == 429
    assert call["error_type"] == "Fake429"
    assert call["content_empty"] is True


# ---------------------------------------------------------------------------
# 429/503 retry rule
# ---------------------------------------------------------------------------

def test_single_retry_on_429(monkeypatch):
    monkeypatch.setattr(instrumentation.time, "sleep", lambda s: None)
    recorder = RunRecorder()
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise Fake429("rate limited")
        return "ok"

    assert _with_retry(recorder, flaky) == "ok"
    assert len(calls) == 2
    assert recorder.n_retries == 1


def test_second_429_is_final(monkeypatch):
    monkeypatch.setattr(instrumentation.time, "sleep", lambda s: None)
    recorder = RunRecorder()
    calls = []

    def always_429():
        calls.append(1)
        raise Fake429("rate limited")

    with pytest.raises(Fake429):
        _with_retry(recorder, always_429)
    assert len(calls) == 2  # one retry, then final
    assert recorder.n_retries == 1


def test_no_retry_on_other_errors():
    recorder = RunRecorder()
    calls = []

    def fails():
        calls.append(1)
        raise ValueError("boom")

    with pytest.raises(ValueError):
        _with_retry(recorder, fails)
    assert len(calls) == 1
    assert recorder.n_retries == 0


# ---------------------------------------------------------------------------
# Wrapper status rules
# ---------------------------------------------------------------------------

def test_query_get_api_empty_dict_is_empty_status():
    original = lambda *a, **k: {}  # noqa: E731
    wrapper = _wrap_query_get_api()(original)
    recorder = RunRecorder()
    set_recorder(recorder)
    try:
        assert wrapper("kg/node", "http://x#vgr") == {}
    finally:
        set_recorder(None)
    assert recorder.tool_calls[0]["status"] == "empty"
    assert recorder.tool_calls[0]["output"]["uri"] == "http://x#vgr"


def test_query_get_api_list_body_is_success():
    """Asset nodes return a LIST at depth=2 (real API + simulator)."""
    node_list = [{"uri": "http://x#vgr", "values": [1.0, 2.0]}]
    wrapper = _wrap_query_get_api()(lambda *a, **k: node_list)
    recorder = RunRecorder()
    set_recorder(recorder)
    try:
        assert wrapper("kg/node", "http://x#vgr") == node_list
    finally:
        set_recorder(None)
    assert recorder.tool_calls[0]["status"] == "success"


def test_query_get_api_success_and_error():
    wrapper = _wrap_query_get_api()(lambda *a, **k: {"data": [1, 2]})
    recorder = RunRecorder()
    set_recorder(recorder)
    try:
        wrapper("kg/node")
    finally:
        set_recorder(None)
    assert recorder.tool_calls[0]["status"] == "success"

    def broken(*a, **k):
        raise RuntimeError("connection refused")

    wrapper = _wrap_query_get_api()(broken)
    recorder = RunRecorder()
    set_recorder(recorder)
    try:
        with pytest.raises(RuntimeError):
            wrapper("kg/node")
    finally:
        set_recorder(None)
    call = recorder.tool_calls[0]
    assert call["status"] == "error"
    assert call["error_type"] == "RuntimeError"
    assert call["error_msg"] == "connection refused"


def test_wrap_tool_success_empty_error():
    wrapper = _wrap_tool("vector_search", "neo4j_vector",
                        lambda r: bool(r))(
        lambda *a, **k: "documentation text")
    recorder = RunRecorder()
    set_recorder(recorder)
    try:
        assert wrapper() == "documentation text"
        wrapper2 = _wrap_tool("vector_search", "neo4j_vector",
                              lambda r: isinstance(r, str) and bool(r.strip()))(
            lambda *a, **k: "   ")
        wrapper2()
    finally:
        set_recorder(None)
    assert recorder.tool_calls[0]["status"] == "success"
    assert recorder.tool_calls[1]["status"] == "empty"


def test_wrap_tool_passthrough_without_recorder():
    wrapper = _wrap_tool("vector_search", "neo4j_vector",
                        lambda r: bool(r))(
        lambda *a, **k: "text")
    assert wrapper() == "text"  # no recorder set -> untouched


def test_dont_know_detection():
    assert _is_dont_know("I don't know the answer to that.")
    assert _is_dont_know("Sorry, I don't know.")
    assert not _is_dont_know("The VGR is idle.")
    assert not _is_dont_know("")


# ---------------------------------------------------------------------------
# generate() with a CallbackManager (legacy LLMChain path)
# ---------------------------------------------------------------------------

def test_patched_generate_accepts_callback_manager():
    """Legacy chains (GraphCypherQAChain -> LLMChain) pass a CallbackManager
    object as callbacks; the wrapper must not call list() on it."""
    from langchain_core.callbacks.manager import CallbackManager

    def fake_generate(self, messages, stop, callbacks, **kwargs):
        for h in callbacks.handlers:
            h.on_llm_start(None, ["p"], run_id="mgr-run")
        result = _llm_result(_usage_message())
        for h in callbacks.handlers:
            h.on_llm_end(result, run_id="mgr-run")
        return result

    original = instrumentation._ORIGINAL_GENERATE
    instrumentation._ORIGINAL_GENERATE = fake_generate
    recorder = RunRecorder()
    set_recorder(recorder)
    try:
        manager = CallbackManager(handlers=[])
        model = SimpleNamespace(model_name="test-model")
        instrumentation._patched_generate(model, ["m"], callbacks=manager)
        instrumentation._patched_generate(model, ["m"], callbacks=manager)
    finally:
        set_recorder(None)
        instrumentation._ORIGINAL_GENERATE = original

    assert len(recorder.llm_calls) == 2
    # response_metadata wins; the instance's model_name is the fallback
    assert all(c["model"] == "mistralai/Mistral-Medium-3.5-128B"
               for c in recorder.llm_calls)
    assert recorder.llm_calls[0]["prompt_tokens"] == 100
    # the caller's manager must not be mutated (shared chain state)
    assert instrumentation._HANDLER not in manager.handlers


def test_patched_generate_predict_path_sets_call_model_for_errors():
    """BaseChatModel.predict() calls generate directly (callbacks None or
    a list), bypassing the patched invoke. A failed call on that path
    must record THIS call's model, not whatever the previous call left
    in the thread-local (live-found: a failed classify call recorded
    the previous run's model while the request carried the correct one).
    """
    def fake_generate(self, messages, stop, callbacks, **kwargs):
        handlers = callbacks if isinstance(callbacks, list) \
            else callbacks.handlers
        for h in handlers:
            h.on_llm_start(None, ["p"], run_id="predict-run")
        for h in handlers:
            h.on_llm_error(ValueError("boom"), run_id="predict-run")
        raise ValueError("boom")

    original = instrumentation._ORIGINAL_GENERATE
    instrumentation._ORIGINAL_GENERATE = fake_generate
    recorder = RunRecorder()
    set_recorder(recorder)
    try:
        instrumentation._thread_local.call_model = "stale-previous-model"
        for name in ("this-call-model", "this-call-model-2"):
            model = SimpleNamespace(model_name=name)
            with pytest.raises(ValueError):
                instrumentation._patched_generate(model, ["m"])
    finally:
        set_recorder(None)
        instrumentation._ORIGINAL_GENERATE = original
        instrumentation._thread_local.call_model = None

    assert len(recorder.llm_calls) == 2
    # error records carry the model of the call that failed, not the
    # stale value from the previous call
    assert [c["model"] for c in recorder.llm_calls] == \
        ["this-call-model", "this-call-model-2"]
    assert all(c["error_type"] == "ValueError" for c in recorder.llm_calls)


# ---------------------------------------------------------------------------
# lru_cache-safe time_parse wrapper
# ---------------------------------------------------------------------------

def test_parse_time_range_wrapper_keeps_cache_clear():
    from datetime import datetime
    from functools import lru_cache

    calls = []

    @lru_cache(maxsize=4)
    def original(self, query):
        calls.append(query)
        return (datetime(2022, 12, 2, 14), datetime(2022, 12, 2, 14, 30))

    wrapper = _wrap_parse_time_range()(original)
    assert wrapper.cache_clear == original.cache_clear

    recorder = RunRecorder()
    set_recorder(recorder)
    try:
        wrapper(None, "on 2022-12-02 from 14:00 to 14:30")
        wrapper(None, "on 2022-12-02 from 14:00 to 14:30")
        assert len(calls) == 1  # still cached through the wrapper
        wrapper.cache_clear()
        wrapper(None, "on 2022-12-02 from 14:00 to 14:30")
        assert len(calls) == 2
    finally:
        set_recorder(None)
    call = recorder.tool_calls[-1]
    assert call["tool"] == "time_parse"
    assert call["status"] == "success"
    assert call["output"] == {"start": "2022-12-02T14:00:00",
                             "end": "2022-12-02T14:30:00"}


# ---------------------------------------------------------------------------
# ts_load wrapper records the loaded time range
# ---------------------------------------------------------------------------

def test_ts_load_wrapper_records_components_and_range():
    import pandas as pd

    df = pd.DataFrame({"value": [1.0, 2.0]})
    original = lambda self, components, time_range=None, **k: {  # noqa: E731
        components[0]: df}
    wrapper = _wrap_ts_load()(original)
    recorder = RunRecorder()
    set_recorder(recorder)
    try:
        from datetime import datetime
        wrapper(None, ["VGR"],
                time_range=(datetime(2022, 12, 2, 14),
                            datetime(2022, 12, 2, 14, 30)))
    finally:
        set_recorder(None)
    call = recorder.tool_calls[0]
    assert call["tool"] == "ts_load"
    assert call["status"] == "success"
    assert call["output"]["components"] == ["VGR"]
    assert call["output"]["start"] == "2022-12-02T14:00:00"
    assert call["output"]["end"] == "2022-12-02T14:30:00"


def test_ts_load_wrapper_empty_result():
    import pandas as pd

    empty = pd.DataFrame()
    wrapper = _wrap_ts_load()(
        lambda self, components, time_range=None, **k: {"VGR": empty})
    recorder = RunRecorder()
    set_recorder(recorder)
    try:
        wrapper(None, ["VGR"])
    finally:
        set_recorder(None)
    assert recorder.tool_calls[0]["status"] == "empty"


# ---------------------------------------------------------------------------
# V-01 helper
# ---------------------------------------------------------------------------

def test_no_active_mock_patches():
    assert no_active_mock_patches() is True
    from unittest import mock
    # explicit start() form registers in _patch._active_patches
    patcher = mock.patch("time.sleep")
    patcher.start()
    try:
        assert no_active_mock_patches() is False
    finally:
        patcher.stop()
    assert no_active_mock_patches() is True


def test_no_active_mock_patches_detects_leftover_mock_on_target():
    from unittest import mock
    import agents.analytics_agent as analytics_module
    with mock.patch.object(analytics_module.AnalyticsAgent, "query"):
        assert no_active_mock_patches() is False
    assert no_active_mock_patches() is True
