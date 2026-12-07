"""Offline tests for get_llm_instance (spec §6 C1–C3).

C1: LLM_PROVIDER=openai_compatible always builds a ChatOpenAI pointing at
    LLM_BASE_URL for every configured model ID; name guessing only applies
    when LLM_PROVIDER is unset.
C2: the output-token cap comes from LLM_MAX_TOKENS.
C3: temperature is parsed as a float from TEMPERATURE in one place.
"""

import yaml
from langchain_openai import ChatOpenAI

from lfl_eval import env
from utils.llm_config import get_llm_instance, get_max_tokens, get_temperature

BASE_URL = "https://example.invalid/v1"


def _configured_model_ids():
    with open(env.CONFIGS_DIR / "models.yaml") as f:
        config = yaml.safe_load(f)
    return [entry["model"] for entry in config["models"]]


def test_c1_openai_compatible_builds_chatopenai_for_all_configs(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("LLM_BASE_URL", BASE_URL)
    monkeypatch.setenv("IDUN_API_KEY", "test-key")
    monkeypatch.setenv("TEMPERATURE", "0")
    monkeypatch.setenv("LLM_MAX_TOKENS", "16384")

    for model_id in _configured_model_ids():
        llm = get_llm_instance(model_name=model_id)
        assert isinstance(llm, ChatOpenAI), model_id
        assert llm.model_name == model_id
        assert llm.openai_api_base == BASE_URL
        assert llm.temperature == 0.0        # C3
        assert llm.max_tokens == 16384       # C2
        assert llm.max_retries == 0          # C1: retries counted by the harness


def test_c1_provider_unset_keeps_openai_guessing(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("CHAT_MODEL", "gpt-4o")
    llm = get_llm_instance()
    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "gpt-4o"


def test_c3_temperature_string_is_coerced(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("LLM_BASE_URL", BASE_URL)
    monkeypatch.setenv("IDUN_API_KEY", "test-key")
    monkeypatch.setenv("TEMPERATURE", "0")
    llm = get_llm_instance(model_name="any-model", temperature="0.0")
    assert llm.temperature == 0.0


def test_c2_c3_env_helpers_have_safe_defaults(monkeypatch):
    monkeypatch.delenv("TEMPERATURE", raising=False)
    monkeypatch.delenv("LLM_MAX_TOKENS", raising=False)
    assert get_temperature() == 0.0
    assert get_max_tokens() == 16384
    monkeypatch.setenv("TEMPERATURE", "not-a-number")
    assert get_temperature() == 0.0
