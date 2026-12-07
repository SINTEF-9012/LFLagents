"""Instrumentation for experiment runs (spec §7.3).

Records every tool/service call and every LLM call of a run into a
thread-local ``RunRecorder``, without changing any agent behaviour:
wrappers only observe and re-raise.

Coverage strategy
-----------------
Every chat model the agents build goes through ``get_llm_instance``, but
the instances are created in three different places (agent constructors,
``Neo4jCypherTool._run`` per call, ``LLMImageAnalyzer`` per vision call),
so attaching callbacks per instance is not feasible. Instead we patch the
two convergence points every LangChain chat-model call funnels through —
``BaseChatModel.invoke`` and ``BaseChatModel.generate`` (legacy chains such
as ``LLMChain.run`` use the generate path; direct calls use invoke) — and
inject a single callback handler via the config. The handler is a
singleton that reads the thread-local recorder.

The 429/503 single-retry rule (spec §7.3) is enforced in the same patch:
one retry after a 10 s backoff, recorded as attempt=2; a second failure
is final. Retries only apply at the outermost instrumented call so nested
paths (generate_prompt -> generate) never retry twice.

Usage:
    instrumentation.install()          # once, before any run
    ...
    rec = RunRecorder(default_purpose="synthesis")
    set_recorder(rec)                  # per run (after reset)
    ... agent.query(...) ...
    set_recorder(None)                 # after the run

When no recorder is active, every wrapper is a transparent pass-through.
"""

import functools
import hashlib
import json
import os
import re
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

from lfl_eval import env

env.setup()

from langchain_core.callbacks import BaseCallbackHandler  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

from utils.llm_config import strip_reasoning  # noqa: E402

MAX_ERROR_MSG = 300  # spec §7.3: error_msg truncated to 300 chars

_thread_local = threading.local()


def current_recorder() -> Optional["RunRecorder"]:
    return getattr(_thread_local, "recorder", None)


def set_recorder(recorder: Optional["RunRecorder"]) -> None:
    _thread_local.recorder = recorder


# ---------------------------------------------------------------------------
# RunRecorder
# ---------------------------------------------------------------------------

class RunRecorder:
    """Holds the current run's records (spec §10 stages/tool_calls/llm_calls)."""

    def __init__(self, default_purpose: str = "synthesis"):
        self.run_id = str(uuid.uuid4())
        self.t0 = time.perf_counter()
        self.default_purpose = default_purpose
        self.tool_calls: List[Dict[str, Any]] = []
        self.llm_calls: List[Dict[str, Any]] = []
        # Stack of active tool/LLM contexts (innermost = last)
        self.contexts: List[Dict[str, Any]] = []
        self.routing: Dict[str, Any] = {}
        # Vision-analysis outputs, for the image-grounding check (spec V4)
        self.vision_outputs: List[str] = []
        # Swallowed {"error": ...} payloads from the context-gathering
        # methods (V-07: failures never hidden)
        self.context_errors: List[Dict[str, Any]] = []
        self.n_retries = 0
        self.n_fallbacks = 0

    # -- context stack ------------------------------------------------------

    def push_context(self, **ctx) -> Dict[str, Any]:
        ctx.setdefault("llm_index", 0)
        self.contexts.append(ctx)
        return ctx

    def pop_context(self) -> None:
        if self.contexts:
            self.contexts.pop()

    def current_context(self) -> Optional[Dict[str, Any]]:
        return self.contexts[-1] if self.contexts else None

    def active_purpose(self) -> str:
        ctx = self.current_context()
        if ctx is None:
            return self.default_purpose
        purpose = ctx.get("purpose")
        if purpose == "cypher_qa":
            # 1st LLM call inside Neo4jCypherTool = generation, rest = answer
            return "cypher_gen" if ctx["llm_index"] == 0 else "cypher_answer"
        return purpose or self.default_purpose

    # -- recording ----------------------------------------------------------

    def record_tool(self, tool: str, service: str, status: str, attempt: int,
                    duration: float, result_size: Optional[int],
                    error_type: Optional[str], error_msg: Optional[str],
                    output: Optional[Dict[str, Any]] = None) -> None:
        record = {
            "seq": len(self.tool_calls) + 1,
            "tool": tool,
            "service": service,
            "status": status,
            "attempt": attempt,
            "duration": round(duration, 4),
            "result_size": result_size,
            "error_type": error_type,
            "error_msg": (error_msg[:MAX_ERROR_MSG] if error_msg else None),
        }
        if output:
            record["output"] = output
        self.tool_calls.append(record)

    def record_llm(self, **fields) -> None:
        fields["seq"] = len(self.llm_calls) + 1
        fields.setdefault("purpose", self.active_purpose())
        self.llm_calls.append(fields)

    def note_context_error(self, agent: str, error: str) -> None:
        self.context_errors.append(
            {"agent": agent, "error": error[:MAX_ERROR_MSG]})

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0


# ---------------------------------------------------------------------------
# LLM capture: callback handler + BaseChatModel patches
# ---------------------------------------------------------------------------

def _http_status_of(error: Exception) -> Optional[int]:
    status = getattr(error, "status_code", None)
    if status:
        return int(status)
    match = re.search(r"\(HTTP status code: (\d+)\)|Error code: (\d+)",
                      str(error))
    if match:
        return int(match.group(1) or match.group(2))
    return None


def _reasoning_chars_of(message: AIMessage) -> int:
    """Count reasoning text reported out-of-band by the endpoint."""
    for source in (getattr(message, "additional_kwargs", None) or {},
                   getattr(message, "response_metadata", None) or {}):
        for key in ("reasoning_content", "reasoning"):
            value = source.get(key)
            if isinstance(value, str) and value:
                return len(value)
    return 0


def _usage_of(message: AIMessage) -> Dict[str, Any]:
    """Merge the standardized and provider-specific usage dicts."""
    usage: Dict[str, Any] = {}
    meta = (getattr(message, "response_metadata", None) or {})
    token_usage = meta.get("token_usage") or {}
    if not token_usage:
        token_usage = (getattr(message, "additional_kwargs", None) or {}) \
            .get("token_usage") or {}
    if token_usage:
        usage.update({k: v for k, v in token_usage.items() if v is not None})
        details = token_usage.get("completion_tokens_details") or {}
        if details.get("reasoning_tokens") is not None:
            usage["reasoning_tokens"] = details["reasoning_tokens"]
    std = getattr(message, "usage_metadata", None) or {}
    usage.setdefault("prompt_tokens", std.get("input_tokens"))
    usage.setdefault("completion_tokens", std.get("output_tokens"))
    usage.setdefault("total_tokens", std.get("total_tokens"))
    return usage


class _RunCallbackHandler(BaseCallbackHandler):
    """Records one llm_calls entry per LLM call (spec §10).

    Stateless: everything is read from the thread-local recorder, so a
    single handler instance can be attached to every model.
    """

    def __init__(self):
        self._starts: Dict[Any, float] = {}

    def on_llm_start(self, serialized, prompts, *, run_id, **kwargs):
        self._starts[run_id] = time.perf_counter()

    def on_llm_end(self, response, *, run_id, **kwargs):
        recorder = current_recorder()
        start = self._starts.pop(run_id, None)
        if recorder is None or start is None:
            return
        duration = time.perf_counter() - start
        message = None
        try:
            message = response.generations[0][0].message
        except (IndexError, AttributeError):
            pass
        content = getattr(message, "content", "") or "" if message else ""
        clean, leaked = strip_reasoning(content if isinstance(content, str) else "")
        usage = _usage_of(message) if message else {}
        meta = (getattr(message, "response_metadata", None) or {}) if message else {}
        # Image metadata, when the active context is a vision call
        ctx = recorder.current_context()
        image_px = image_bytes = image_sha1 = None
        has_image = False
        if ctx and ctx.get("image_path"):
            has_image = True
            image_px, image_bytes, image_sha1 = _image_info(ctx["image_path"])
        attempt = getattr(_thread_local, "invoke_attempt", 1)
        recorder.record_llm(
            purpose=recorder.active_purpose(),
            model=meta.get("model_name") or meta.get("model")
            or getattr(_thread_local, "call_model", None),
            attempt=attempt,
            duration=round(duration, 4),
            http_status=200,
            finish_reason=meta.get("finish_reason"),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
            reasoning_tokens=usage.get("reasoning_tokens"),
            reasoning_chars=_reasoning_chars_of(message) if message else 0,
            has_image=has_image,
            image_px=image_px,
            image_bytes=image_bytes,
            image_sha1=image_sha1,
            content_empty=not bool(clean.strip()),
            think_leaked=leaked,
        )
        # Advance the cypher gen -> answer sequence counter
        ctx = recorder.current_context()
        if ctx and ctx.get("purpose") == "cypher_qa":
            ctx["llm_index"] = ctx.get("llm_index", 0) + 1

    def on_llm_error(self, error, *, run_id, **kwargs):
        recorder = current_recorder()
        start = self._starts.pop(run_id, None)
        if recorder is None or start is None:
            return
        duration = time.perf_counter() - start
        attempt = getattr(_thread_local, "invoke_attempt", 1)
        recorder.record_llm(
            purpose=recorder.active_purpose(),
            model=getattr(_thread_local, "call_model", None),
            attempt=attempt,
            duration=round(duration, 4),
            http_status=_http_status_of(error),
            finish_reason=None,
            prompt_tokens=None,
            completion_tokens=None,
            reasoning_tokens=None,
            reasoning_chars=0,
            has_image=False,
            content_empty=True,
            think_leaked=False,
            error_type=type(error).__name__,
            error_msg=str(error)[:MAX_ERROR_MSG],
        )
        # A failed call still consumes a slot in the gen -> answer sequence
        ctx = recorder.current_context()
        if ctx and ctx.get("purpose") == "cypher_qa":
            ctx["llm_index"] = ctx.get("llm_index", 0) + 1


def _image_info(path: str):
    """(px, bytes, sha1) of a PNG, or (None, None, None) if unreadable."""
    from lfl_eval.chart_cache import _png_px
    from pathlib import Path
    try:
        p = Path(path)
        data = p.read_bytes()
        return list(_png_px(p)), len(data), hashlib.sha1(data).hexdigest()
    except Exception:
        return None, None, None


_HANDLER = _RunCallbackHandler()

# Depth guard: retry only at the outermost instrumented call
_thread_local.llm_depth = 0


def _with_retry(recorder: RunRecorder, call: Callable[[], Any]) -> Any:
    """The harness-wide single retry on 429/503 (spec §7.3)."""
    depth = getattr(_thread_local, "llm_depth", 0)
    if depth > 0:
        # Nested path (e.g. generate_prompt -> generate): never retry twice
        return call()
    attempts = 0
    while True:
        attempts += 1
        _thread_local.invoke_attempt = attempts
        try:
            return call()
        except Exception as e:
            if _http_status_of(e) in (429, 503) and attempts == 1:
                recorder.n_retries += 1
                time.sleep(10)
                continue
            raise


def _instrumented_call(config_callbacks: List, call: Callable[[], Any]) -> Any:
    """Attach the handler (if absent) and run with the retry rule.

    ``config_callbacks`` is a handler list (invoke path) or a CallbackManager
    already rebuilt with the handler attached (legacy generate path).
    """
    recorder = current_recorder()
    if recorder is None:
        return call()
    if isinstance(config_callbacks, list) \
            and not any(c is _HANDLER for c in config_callbacks):
        config_callbacks.append(_HANDLER)
    _thread_local.llm_depth = getattr(_thread_local, "llm_depth", 0) + 1
    try:
        return _with_retry(recorder, call)
    finally:
        _thread_local.llm_depth -= 1


def _patched_invoke(self, input, config=None, *, stop=None, **kwargs):
    # Remember the model for this call: error responses carry no
    # response_metadata, so records of failed calls take it from here.
    _thread_local.call_model = getattr(self, "model_name", None) \
        or getattr(self, "model", None)
    config = dict(config or {})
    callbacks = list(config.get("callbacks") or [])
    config["callbacks"] = callbacks
    return _instrumented_call(
        callbacks,
        lambda: _ORIGINAL_INVOKE(self, input, config, stop=stop, **kwargs),
    )


def _patched_generate(self, messages, stop=None, callbacks=None, **kwargs):
    from langchain_core.callbacks.manager import BaseCallbackManager
    # Remember the model on EVERY generate path, not just the legacy
    # CallbackManager one: BaseChatModel.predict() calls generate
    # directly (bypassing the patched invoke), so a call through predict
    # would otherwise leave a stale call_model from the previous call
    # (seen live: a failed classify call recorded the previous run's
    # model while the request carried the correct one).
    _thread_local.call_model = getattr(self, "model_name", None) \
        or getattr(self, "model", None)
    if isinstance(callbacks, BaseCallbackManager):
        # Legacy chains (GraphCypherQAChain -> LLMChain) pass a manager
        # rather than a handler list. Rebuild it with our handler added,
        # keeping parent-run linkage so tracing is unaffected.
        cb_list = callbacks
        if not any(h is _HANDLER for h in callbacks.handlers):
            cb_list = type(callbacks)(
                handlers=[*callbacks.handlers, _HANDLER],
                inheritable_handlers=list(callbacks.inheritable_handlers),
                parent_run_id=callbacks.parent_run_id,
                tags=list(callbacks.tags or []),
                metadata=dict(callbacks.metadata or {}),
            )
    else:
        cb_list = list(callbacks or [])
    return _instrumented_call(
        cb_list,
        lambda: _ORIGINAL_GENERATE(self, messages, stop, cb_list, **kwargs),
    )


# ---------------------------------------------------------------------------
# Tool / service wrappers (spec §7.3 table)
# ---------------------------------------------------------------------------

def _is_dont_know(text: str) -> bool:
    lowered = (text or "").strip().lower()
    return bool(lowered) and any(
        marker in lowered for marker in
        ("i don't know", "i don't know the answer", "i do not know",
         "don't know", "no answer", "i'm not sure", "unable to answer")
    )


def _wrap_tool(tool: str, service: str, success_fn: Callable[[Any], bool],
               purpose: Optional[str] = None,
               output_fn: Optional[Callable[[Any], Dict]] = None):
    """Wrapper factory: record one tool_calls entry per call, re-raise."""
    def decorator(original):
        @functools.wraps(original)
        def wrapper(*args, **kwargs):
            recorder = current_recorder()
            if recorder is None:
                return original(*args, **kwargs)
            ctx = recorder.push_context(tool=tool, purpose=purpose)
            start = time.perf_counter()
            error = None
            result = None
            try:
                result = original(*args, **kwargs)
                return result
            except Exception as e:
                error = e
                raise
            finally:
                duration = time.perf_counter() - start
                recorder.pop_context()
                if error is not None:
                    status = "error"
                elif success_fn(result):
                    status = "success"
                else:
                    status = "empty"
                size = None
                try:
                    if result is not None:
                        size = len(str(result))
                except Exception:
                    size = None
                output = None
                if output_fn and error is None:
                    try:
                        output = output_fn(result)
                    except Exception:
                        output = None
                recorder.record_tool(
                    tool=tool, service=service, status=status, attempt=1,
                    duration=duration, result_size=size,
                    error_type=type(error).__name__ if error else None,
                    error_msg=str(error) if error else None,
                    output=output,
                )
        return wrapper
    return decorator


def _wrap_get_token():
    """get_token: success = no exception (the API raises on non-200)."""
    def decorator(original):
        @functools.wraps(original)
        def wrapper(*args, **kwargs):
            recorder = current_recorder()
            if recorder is None:
                return original(*args, **kwargs)
            start = time.perf_counter()
            error = None
            try:
                result = original(*args, **kwargs)
                return result
            except Exception as e:
                error = e
                raise
            finally:
                recorder.record_tool(
                    tool="sindit_token", service="sindit",
                    status="error" if error else "success", attempt=1,
                    duration=time.perf_counter() - start,
                    result_size=None,
                    error_type=type(error).__name__ if error else None,
                    error_msg=str(error) if error else None,
                )
        return wrapper
    return decorator


def _wrap_query_get_api():
    """query_get_api: success = 200 and non-empty JSON (the API returns
    {} instead of raising on HTTP errors)."""
    def decorator(original):
        @functools.wraps(original)
        def wrapper(endpoint, uri=None, uri_key="node_uri"):
            recorder = current_recorder()
            if recorder is None:
                return original(endpoint, uri, uri_key)
            start = time.perf_counter()
            error = None
            result = None
            try:
                result = original(endpoint, uri, uri_key)
                return result
            except Exception as e:
                error = e
                raise
            finally:
                # success = 200 + non-empty JSON. Asset nodes come back as a
                # LIST at depth=2 (both the real API and the simulator), so
                # requiring a dict here would misclassify real data as empty.
                ok = error is None and bool(result)
                recorder.record_tool(
                    tool=f"sindit_get:{endpoint}", service="sindit",
                    status="error" if error else ("success" if ok else "empty"),
                    attempt=1,
                    duration=time.perf_counter() - start,
                    result_size=len(str(result)) if result else 0,
                    error_type=type(error).__name__ if error else None,
                    error_msg=str(error) if error else None,
                    output={"endpoint": endpoint, "uri": uri},
                )
        return wrapper
    return decorator


def _wrap_parse_time_range():
    """lru_cache-safe wrapper: clear_cache() calls .cache_clear() on the
    class attribute, so the wrapper must expose it."""
    def _output(result):
        try:
            return {"start": result[0].isoformat(),
                    "end": result[1].isoformat()}
        except Exception:
            return None

    def decorator(original):
        wrapper = _wrap_tool(
            "time_parse", "local",
            lambda r: r is not None and len(r) == 2,
            output_fn=_output,
        )(original)
        # expose lru_cache surface so AnalyticsAgent.clear_cache() still works
        wrapper.cache_clear = original.cache_clear
        wrapper.cache_info = original.cache_info
        wrapper.__wrapped__ = getattr(original, "__wrapped__", original)
        return wrapper
    return decorator


def _wrap_chart_render():
    """chart_render: success = PNG exists; record px + SHA-1 (spec §9)."""
    def decorator(original):
        @functools.wraps(original)
        def wrapper(self, component, data, time_range=None):
            recorder = current_recorder()
            if recorder is None:
                return original(self, component, data, time_range)
            start = time.perf_counter()
            error = None
            result = None
            try:
                result = original(self, component, data, time_range)
                return result
            except Exception as e:
                error = e
                raise
            finally:
                duration = time.perf_counter() - start
                from pathlib import Path
                exists = bool(result) and Path(result).exists()
                px = sha1 = size = None
                output = None
                if exists:
                    info = _image_info(result)
                    px, size, sha1 = info
                    output = {"path": result, "px": px,
                              "bytes": size, "sha1": sha1}
                recorder.record_tool(
                    tool="chart_render", service="local",
                    status="error" if error else ("success" if exists else "empty"),
                    attempt=1, duration=duration,
                    result_size=size,
                    error_type=type(error).__name__ if error else None,
                    error_msg=str(error) if error else None,
                    output=output,
                )
        return wrapper
    return decorator


def _wrap_vision():
    """vision_analysis tool: success = non-empty content, no error."""
    def decorator(original):
        @functools.wraps(original)
        def wrapper(self, image_path, process_data_summary):
            recorder = current_recorder()
            if recorder is None:
                return original(self, image_path, process_data_summary)
            recorder.push_context(purpose="vision_analysis",
                                  image_path=image_path)
            start = time.perf_counter()
            error = None
            result = None
            try:
                result = original(self, image_path, process_data_summary)
                return result
            except Exception as e:
                error = e
                raise
            finally:
                duration = time.perf_counter() - start
                recorder.pop_context()
                ok = error is None and isinstance(result, str) and bool(result.strip())
                if ok:
                    recorder.vision_outputs.append(result)
                recorder.record_tool(
                    tool="vision_analysis", service="idun_llm",
                    status="error" if error else ("success" if ok else "empty"),
                    attempt=1, duration=duration,
                    result_size=len(result) if isinstance(result, str) else None,
                    error_type=type(error).__name__ if error else None,
                    error_msg=str(error) if error else None,
                )
        return wrapper
    return decorator


def _wrap_ts_load():
    """ts_load: success = non-empty frames; record components + the time
    range actually loaded (the single-agent baseline passes explicit
    start/end instead of calling the parser, so the time-parse stage
    falls back to this output)."""
    def decorator(original):
        @functools.wraps(original)
        def wrapper(self, components, time_range=None, **kwargs):
            recorder = current_recorder()
            if recorder is None:
                return original(self, components, time_range, **kwargs)
            ctx = recorder.push_context(tool="ts_load")
            start = time.perf_counter()
            error = None
            result = None
            try:
                result = original(self, components, time_range, **kwargs)
                return result
            except Exception as e:
                error = e
                raise
            finally:
                duration = time.perf_counter() - start
                recorder.pop_context()
                ok = (error is None and isinstance(result, dict) and bool(result)
                      and any(getattr(df, "empty", True) is False
                              for df in result.values()))
                output = None
                if error is None:
                    output = {"components": list(result.keys()) if isinstance(result, dict) else []}
                    try:
                        if time_range and len(time_range) == 2:
                            output["start"] = time_range[0].isoformat()
                            output["end"] = time_range[1].isoformat()
                    except Exception:
                        pass
                recorder.record_tool(
                    tool="ts_load", service="ts_store",
                    status="error" if error else ("success" if ok else "empty"),
                    attempt=1, duration=duration,
                    result_size=len(str(result)) if result is not None else None,
                    error_type=type(error).__name__ if error else None,
                    error_msg=str(error) if error else None,
                    output=output,
                )
        return wrapper
    return decorator


def _wrap_context_method(agent_name: str, has_error_fn: Callable[[Any], bool]):
    """Context-gathering wrappers: catch swallowed {"error": ...} (V-07)."""
    def decorator(original):
        @functools.wraps(original)
        def wrapper(*args, **kwargs):
            recorder = current_recorder()
            if recorder is None:
                return original(*args, **kwargs)
            result = original(*args, **kwargs)
            if has_error_fn(result):
                recorder.note_context_error(
                    agent_name, json.dumps(result, default=str)[:MAX_ERROR_MSG])
            return result
        return wrapper
    return decorator


# ---------------------------------------------------------------------------
# Routing capture (instance-level, set up by the multi-agent runner)
# ---------------------------------------------------------------------------

def wrap_routing(agent) -> None:
    """Record routed_agents / method / max_semantic_score (spec §10 routing).

    Wraps ``classify_query_type`` and ``_semantic_classify_query`` on the
    instance only (the class stays untouched).
    """
    original_classify = agent.classify_query_type
    original_semantic = agent._semantic_classify_query

    def semantic_wrapper(query, similarity_threshold: float = 0.7):
        scores = original_semantic(query, similarity_threshold)
        recorder = current_recorder()
        if recorder is not None and isinstance(scores, dict):
            recorder.routing["max_semantic_score"] = round(max(scores.values()), 4)
            recorder.routing["semantic_scores"] = {
                k: round(v, 4) for k, v in scores.items()}
        return scores

    def classify_wrapper(query):
        recorder = current_recorder()
        if recorder is None:
            return original_classify(query)
        recorder.push_context(purpose="classify")
        try:
            result = original_classify(query)
        finally:
            recorder.pop_context()
        recorder.routing["routed_agents"] = sorted(
            name for name, needed in result.items()
            if needed is True and isinstance(name, str)
        )
        method = "semantic" if recorder.routing.get(
            "max_semantic_score", 0) > 0.8 else "llm_fallback"
        recorder.routing["method"] = method
        if method == "llm_fallback":
            recorder.n_fallbacks += 1
        return result

    agent._semantic_classify_query = semantic_wrapper
    agent.classify_query_type = classify_wrapper


# ---------------------------------------------------------------------------
# install() / restore()
# ---------------------------------------------------------------------------

_PATCHES: List[tuple] = []
_ORIGINAL_INVOKE = None
_ORIGINAL_GENERATE = None


def _patch_attr(obj, name, wrapper_factory) -> None:
    original = getattr(obj, name)
    wrapper = wrapper_factory(original)
    _set_attr(obj, name, wrapper)
    _PATCHES.append((obj, name, original))


def _set_attr(obj, name, value) -> None:
    try:
        setattr(obj, name, value)
    except TypeError:
        # Some targets are frozen (e.g. pydantic class attrs); fall back to
        # patching on the class dict directly
        object.__setattr__(obj, name, value)


def install() -> None:
    """Monkeypatch every wrapped target. Idempotent."""
    global _ORIGINAL_INVOKE, _ORIGINAL_GENERATE
    if _PATCHES or _ORIGINAL_INVOKE is not None:
        return

    import agents.analytics_agent as analytics_module
    import agents.monitoring_agent as monitoring_module
    import agents.retriever_agent as retriever_module
    import utils.sindit_api as sindit_module
    from langchain_core.language_models.chat_models import BaseChatModel

    # --- LLM capture -----------------------------------------------------
    _ORIGINAL_INVOKE = BaseChatModel.invoke
    _ORIGINAL_GENERATE = BaseChatModel.generate
    BaseChatModel.invoke = _patched_invoke
    BaseChatModel.generate = _patched_generate

    # --- Retriever tools -------------------------------------------------
    _patch_attr(retriever_module.Neo4jVectorTool, "_run",
                _wrap_tool("vector_search", "neo4j_vector",
                           lambda r: isinstance(r, str) and bool(r.strip())))
    _patch_attr(retriever_module.Neo4jCypherTool, "_run",
                _wrap_tool("cypher_qa", "neo4j_cypher",
                           lambda r: isinstance(r, str) and bool(r.strip())
                           and not _is_dont_know(r),
                           purpose="cypher_qa"))
    _patch_attr(retriever_module.RetrieverAgent, "get_documentation_context",
                _wrap_context_method(
                    "RetrieverAgent",
                    lambda r: isinstance(r, dict) and "error" in r))

    # --- Monitoring / SINDIT ---------------------------------------------
    # query_get_api is name-imported in agents.monitoring_agent, so both
    # bindings must be patched (spec §7.3)
    _patch_attr(sindit_module, "get_token", _wrap_get_token())
    _patch_attr(sindit_module, "query_get_api", _wrap_query_get_api())
    _patch_attr(monitoring_module, "query_get_api", _wrap_query_get_api())
    _patch_attr(monitoring_module.MonitoringAgent, "get_realtime_context",
                _wrap_context_method(
                    "MonitoringAgent",
                    lambda r: isinstance(r, dict)
                    and (isinstance(r.get("realtime_data"), dict)
                         and "error" in r["realtime_data"])))

    # --- Analytics ---------------------------------------------------------
    _patch_attr(analytics_module.AnalyticsAgent, "parse_time_range_from_query",
                _wrap_parse_time_range())
    _patch_attr(analytics_module.AnalyticsAgent, "load_component_data",
                _wrap_ts_load())
    for name in ("get_component_metrics", "analyze_cycles",
                 "generate_data_summary"):
        _patch_attr(analytics_module.AnalyticsAgent, name,
                    _wrap_tool("ts_analyse", "local",
                               lambda r: r is not None and bool(r)))
    _patch_attr(analytics_module.AnalyticsAgent, "_save_chart_for_llm",
                _wrap_chart_render())
    _patch_attr(analytics_module.AnalyticsAgent, "query",
                _wrap_context_method(
                    "AnalyticsAgent",
                    lambda r: isinstance(r, dict)
                    and ("error" in r or r.get("success") is False)))

    # --- Vision ------------------------------------------------------------
    from utils.llm_image_explanation import LLMImageAnalyzer
    _patch_attr(LLMImageAnalyzer, "analyze_with_data_and_image",
                _wrap_vision())
    # generate_comprehensive_process_explanation routes to this method when a
    # custom prompt is given (e.g. the single-agent baseline's explain_chart
    # always passes one) - it must be instrumented too, or those vision calls
    # are recorded as plain agent steps with no vision stage credit.
    _patch_attr(LLMImageAnalyzer,
                "analyze_with_data_image_and_custom_prompt", _wrap_vision())


def restore() -> None:
    """Undo every patch (used by tests and after the experiment session)."""
    global _ORIGINAL_INVOKE, _ORIGINAL_GENERATE
    for obj, name, original in _PATCHES:
        try:
            setattr(obj, name, original)
        except TypeError:
            object.__setattr__(obj, name, original)
    _PATCHES.clear()
    if _ORIGINAL_INVOKE is not None:
        from langchain_core.language_models.chat_models import BaseChatModel
        BaseChatModel.invoke = _ORIGINAL_INVOKE
        BaseChatModel.generate = _ORIGINAL_GENERATE
        _ORIGINAL_INVOKE = None
        _ORIGINAL_GENERATE = None


def no_active_mock_patches() -> bool:
    """V-01 helper: True when no unittest.mock patch is active and no
    wrapped target carries a mock leftover.

    ``_patch._active_patches`` only records patches started via
    ``.start()`` (the ``with`` form never registers), so the targets are
    also inspected directly: a leaked/active mock on any wrapped
    attribute is a NonCallableMock instance.
    """
    import unittest.mock
    active = getattr(unittest.mock._patch, "_active_patches", None)
    if active and len(list(active)) > 0:
        return False
    # Import each module independently: some agent modules need a live
    # service at import time; whatever imports gets inspected, and the
    # _active_patches check above covers the rest.
    targets = []

    def _collect(module_name, names):
        """names are 'Class.attr' dotted paths; unresolvable -> skipped."""
        try:
            module = __import__(module_name, fromlist=["_"])
        except Exception:
            return
        for dotted in names:
            try:
                obj = module
                for part in dotted.split("."):
                    obj = getattr(obj, part)
                targets.append(obj)
            except Exception:
                pass

    _collect("agents.analytics_agent",
             ["AnalyticsAgent.parse_time_range_from_query",
              "AnalyticsAgent.load_component_data",
              "AnalyticsAgent._save_chart_for_llm",
              "AnalyticsAgent.query"])
    _collect("agents.monitoring_agent",
             ["MonitoringAgent.get_realtime_context"])
    _collect("agents.retriever_agent",
             ["Neo4jVectorTool._run", "Neo4jCypherTool._run",
              "RetrieverAgent.get_documentation_context"])
    _collect("utils.llm_image_explanation",
             ["LLMImageAnalyzer.analyze_with_data_and_image"])
    return not any(isinstance(t, unittest.mock.NonCallableMock)
                   for t in targets)
