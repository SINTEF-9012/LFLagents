"""Offline tests for the experiment driver (spec §13 schedules, §11 V-01)."""

import json
from unittest import mock

from lfl_eval import env
from lfl_eval.run_experiment import (build_schedule, entry_key,
                                     load_experiment_config, main,
                                     model_entries, resume_keys,
                                     select_questions)

CONFIGS = env.CONFIGS_DIR

RQ2 = load_experiment_config(CONFIGS / "experiment_rq2.yaml")
RQ3 = load_experiment_config(CONFIGS / "experiment_rq3.yaml")
RQ2_QUESTIONS = select_questions(RQ2)
RQ3_QUESTIONS = select_questions(RQ3)


def test_rq2_selects_25_non_text_questions():
    assert len(RQ2_QUESTIONS) == 25
    assert all(not q["id"].endswith("-text") for q in RQ2_QUESTIONS)


def test_rq3_selects_5_tiers_with_text_control():
    tiers = sorted({q["tier"] for q in RQ3_QUESTIONS})
    assert tiers == ["T1", "T2", "T3", "T3-text", "T4"]
    assert len(RQ3_QUESTIONS) == 25
    assert sum(1 for q in RQ3_QUESTIONS
               if q["tier"] == "T3-text") == 5


def test_question_ids_override_picks_exact_questions_in_order():
    config = {"question_ids": ["S3-Q02-text", "S1-Q01"]}
    questions = select_questions(config)
    assert [q["id"] for q in questions] == ["S3-Q02-text", "S1-Q01"]
    assert questions[0]["tier"] == "T3-text"


def test_question_ids_override_rejects_unknown_ids():
    import pytest
    with pytest.raises(SystemExit):
        select_questions({"question_ids": ["S1-Q01", "nope"]})


def test_schedule_is_deterministic():
    models = model_entries(RQ2)
    first = build_schedule(RQ2, RQ2_QUESTIONS, models)
    second = build_schedule(RQ2, RQ2_QUESTIONS, models)
    assert [(e["model_id"], e["architecture"], e["question"]["id"],
             e["repetition"]) for e in first] == \
           [(e["model_id"], e["architecture"], e["question"]["id"],
             e["repetition"]) for e in second]


def test_rq2_schedule_interleaves_both_architectures_per_slot():
    models = model_entries(RQ2)
    schedule = build_schedule(RQ2, RQ2_QUESTIONS, models)
    assert len(schedule) == 200
    slots = {}
    for entry in schedule:
        slots.setdefault((entry["question"]["id"], entry["repetition"]),
                         []).append(entry["architecture"])
    assert len(slots) == 100
    for archs in slots.values():
        assert sorted(archs) == ["multi_agent", "single_agent"]


def test_rq1_schedule_size():
    rq1 = load_experiment_config(CONFIGS / "experiment_rq1.yaml")
    questions = select_questions(rq1)
    models = model_entries(rq1)
    schedule = build_schedule(rq1, questions, models)
    assert len(schedule) == 100
    assert all(e["architecture"] == "multi_agent" for e in schedule)


def test_rq3_schedule_round_robin_demo_first():
    models = model_entries(RQ3)
    ids = [m["id"] for m in models]
    assert ids[0] in ("D4-deepseek", "D5-glm")  # DEMO first
    schedule = build_schedule(RQ3, RQ3_QUESTIONS, models)
    assert len(schedule) == 625
    # every slot runs all five configs
    slots = {}
    for entry in schedule:
        slots.setdefault((entry["question"]["id"], entry["repetition"]),
                         []).append(entry["model_id"])
    assert len(slots) == 125
    for model_ids in slots.values():
        assert sorted(model_ids) == sorted(
            ["D1-kimi", "D2-qwen", "D3-mistral", "D4-deepseek", "D5-glm"])


def test_resume_keys_and_entry_key(tmp_path):
    runs_path = tmp_path / "runs.jsonl"
    record = {
        "config": {"model_id": "D3-mistral"},
        "architecture": "multi_agent",
        "question_id": "S1-Q01",
        "repetition": 1,
        "warmup": False,
    }
    runs_path.write_text(json.dumps(record) + "\n")
    keys = resume_keys(runs_path)
    assert ("D3-mistral", "multi_agent", "S1-Q01", 1) in keys

    models = model_entries(RQ2)
    schedule = build_schedule(RQ2, RQ2_QUESTIONS, models)
    entry = next(e for e in schedule
                 if e["question"]["id"] == "S1-Q01"
                 and e["repetition"] == 1
                 and e["architecture"] == "multi_agent")
    assert entry_key(entry) in keys
    remaining = [e for e in schedule if entry_key(e) not in keys]
    assert len(remaining) == len(schedule) - 1


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = main(["--config", str(CONFIGS / "experiment_rq1.yaml"),
                 "--dry-run"])
    assert code == 0
    out = capsys.readouterr().out
    assert "schedule:  100 runs" in out
    assert "V-01" in out
    # nothing written for a dry run
    runs = (env.RESULTS_DIR / "raw" / "rq1_multi_agent" / "runs.jsonl")
    assert not runs.exists()


def test_v01_refusal_with_active_mock_patch():
    patcher = mock.patch("time.sleep")
    patcher.start()  # the with-form never registers in _active_patches
    try:
        try:
            main(["--config", str(CONFIGS / "experiment_rq1.yaml"),
                  "--dry-run"])
        except SystemExit as e:
            assert "V-01" in str(e)
        else:
            raise AssertionError("expected V-01 refusal")
    finally:
        patcher.stop()
