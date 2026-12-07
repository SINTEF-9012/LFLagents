"""Offline tests for the eval configuration (spec §3, Phase 0 scaffold)."""

from pathlib import Path

import yaml

EVAL_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_MODEL_FIELDS = {"id", "model", "params_b", "reasoning_default", "status"}
EXPECTED_MODELS = {
    "D1-kimi": "moonshotai/Kimi-K2.6",
    "D2-qwen": "Qwen/Qwen3.8-27B-FP8",
    "D3-mistral": "mistralai/Mistral-Medium-3.5-128B",
    "D4-deepseek": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "D5-glm": "zai-org/GLM-5.3-Flash",
}


def load_models_yaml():
    with open(EVAL_ROOT / "configs" / "models.yaml") as f:
        return yaml.safe_load(f)


def test_models_yaml_has_five_configs():
    config = load_models_yaml()
    assert len(config["models"]) == 5


def test_models_yaml_fields_and_ids():
    config = load_models_yaml()
    for model in config["models"]:
        missing = REQUIRED_MODEL_FIELDS - set(model)
        assert not missing, f"{model.get('id')} missing fields: {missing}"
    assert {m["id"]: m["model"] for m in config["models"]} == EXPECTED_MODELS


def test_models_yaml_defaults_match_spec():
    config = load_models_yaml()
    assert config["defaults"] == {"temperature": 0, "max_tokens": 16384, "timeout_s": 300}
    assert config["endpoint"] == "https://llm.hpc.ntnu.no/v1"
    assert config["api_key_env"] == "IDUN_API_KEY"


def test_skeleton_present():
    assert (EVAL_ROOT / "lfl_eval" / "preflight.py").exists()
    assert (EVAL_ROOT / "questions").is_dir()
    assert (EVAL_ROOT / "reference_charts").is_dir()
