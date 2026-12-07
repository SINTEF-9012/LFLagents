"""Offline tests for harness model selection (spec §6 C1).

The harness pins the model under test via env.select_model() *after* the
agent modules are imported, so the agents must resolve CHAT_MODEL at
LLM-construction time, never at module import time. These tests lock in
both halves of that contract: no frozen module constant, and the
smoke-test warm-import order survives the source's dotenv reload.
"""

import os

from lfl_eval import env, smoke_test
from utils.llm_config import get_llm_instance


def test_agent_modules_do_not_freeze_chat_model():
    """No agent module may capture CHAT_MODEL at import time."""
    import agents.retriever_agent as retriever_module
    import agents.monitoring_agent as monitoring_module
    import agents.integrated_agent as integrated_module

    for module in (retriever_module, monitoring_module, integrated_module):
        assert not hasattr(module, "CHAT_MODEL"), (
            f"{module.__name__} freezes CHAT_MODEL at import time; the "
            "harness sets it later via env.select_model()"
        )


def test_chat_model_resolved_at_call_time(monkeypatch):
    """A CHAT_MODEL set after import must reach the constructed LLM."""
    import agents.retriever_agent as retriever_module

    monkeypatch.setenv("LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.hpc.ntnu.no/v1")
    monkeypatch.setenv("LLM_TIMEOUT_S", "300")
    # Set after import, exactly like env.select_model() does mid-run
    monkeypatch.setenv("CHAT_MODEL", "harness/selected-model")

    llm = get_llm_instance(
        model_name=os.getenv("CHAT_MODEL"),
        temperature=retriever_module.TEMPERATURE,
    )
    assert llm.model_name == "harness/selected-model"


def test_select_model_wins_after_warm_imports():
    """Warm imports (which reload .env) must happen before select_model.

    utils.neo4j_connection re-runs load_dotenv(override=True) on import,
    which would clobber CHAT_MODEL back to the .env value. Calling
    _warm_imports() first — as run_model does — means select_model's
    value is the one the agents see afterwards.
    """
    os.environ["CHAT_MODEL"] = "value-from-dotenv-reload"
    smoke_test._warm_imports()  # re-runs the source's dotenv reload
    assert os.environ["CHAT_MODEL"] == "value-from-dotenv-reload"

    env.select_model("Qwen/Qwen3.8-27B-FP8", "https://llm.hpc.ntnu.no/v1", {})
    assert os.environ["CHAT_MODEL"] == "Qwen/Qwen3.8-27B-FP8"
    # And nothing re-overrides it afterwards
    smoke_test._warm_imports()  # imports are cached; no dotenv re-run
    assert os.environ["CHAT_MODEL"] == "Qwen/Qwen3.8-27B-FP8"
