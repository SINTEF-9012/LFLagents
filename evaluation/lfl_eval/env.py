"""Environment setup for the LFL evaluation harness (spec §4).

Loads the repo .env, puts src/ on sys.path (the agents import from
``utils`` and ``agents``), and provides paths used across the harness.
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# lfl_eval/lfl_eval/env.py -> repo root
EVAL_ROOT = Path(__file__).resolve().parent.parent   # lfl_eval
REPO_ROOT = EVAL_ROOT.parent                         # repository root
SRC_DIR = REPO_ROOT / "src"
RESULTS_DIR = EVAL_ROOT / "results"
QUESTIONS_DIR = EVAL_ROOT / "questions"
CONFIGS_DIR = EVAL_ROOT / "configs"
REFERENCE_CHARTS_DIR = EVAL_ROOT / "reference_charts"


_setup_done = False


def setup() -> None:
    """Load .env and make src/ importable. Safe to call repeatedly.

    The .env load happens only on the FIRST call: load_dotenv(override=True)
    would clobber the model selected by select_model() if a module imported
    lazily mid-run (e.g. chart_cache via instrumentation._image_info) were
    to run it again. Later calls only ensure src/ is importable.
    """
    global _setup_done
    if not _setup_done:
        load_dotenv(REPO_ROOT / ".env", override=True)
        _setup_done = True
    src = str(SRC_DIR)
    if src not in sys.path:
        sys.path.insert(0, src)


def get(key: str, default: str = None) -> str:
    """Read an environment variable (after setup())."""
    value = os.getenv(key, default)
    if value is not None:
        value = value.strip().strip('"')
    return value


def load_models_config() -> dict:
    """Load configs/models.yaml (spec §3)."""
    import yaml

    with open(CONFIGS_DIR / "models.yaml") as f:
        return yaml.safe_load(f)


def select_model(model_id: str, endpoint: str, defaults: dict = None) -> None:
    """Point the agents' LLM config at one IDUN model for a run.

    The source reads its LLM settings from the environment (spec §6 C1-C3),
    so setting these variables is how the harness selects the model under
    test without changing any agent code.
    """
    defaults = defaults or {}
    os.environ["LLM_PROVIDER"] = "openai_compatible"
    os.environ["LLM_BASE_URL"] = endpoint
    os.environ["CHAT_MODEL"] = model_id
    os.environ["TEMPERATURE"] = str(defaults.get("temperature", 0))
    os.environ["LLM_MAX_TOKENS"] = str(defaults.get("max_tokens", 16384))
    os.environ.setdefault("LLM_TIMEOUT_S", str(defaults.get("timeout_s", 300)))
    # Spec §6 C5: the harness runs with small, deterministic chart exports
    os.environ.setdefault("CHART_SCALE", "1")
