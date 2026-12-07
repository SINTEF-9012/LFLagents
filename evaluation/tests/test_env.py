"""Offline tests for harness environment setup (spec §4, Phase 0 scaffold)."""

from lfl_eval import env


def test_setup_puts_src_on_path():
    env.setup()
    assert str(env.SRC_DIR) in __import__("sys").path


def test_repo_layout_paths_exist():
    assert env.REPO_ROOT.is_dir()
    assert env.SRC_DIR.is_dir()
    assert (env.SRC_DIR / "agents" / "integrated_agent.py").exists()
    assert (env.REPO_ROOT / "factory_data").is_dir()


def test_get_strips_quotes():
    import os

    os.environ["_LFL_EVAL_TEST_VAR"] = '"quoted"'
    try:
        assert env.get("_LFL_EVAL_TEST_VAR") == "quoted"
    finally:
        del os.environ["_LFL_EVAL_TEST_VAR"]
