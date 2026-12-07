"""Experiment driver (spec §12 Phase 4, §13).

Builds a seeded run schedule from an experiment config, then executes it
against the live services, appending one §10 JSON record per run to
``results/raw/<experiment_id>/runs.jsonl`` (append-only + fsync).

CLI:
    python -m lfl_eval.run_experiment --config configs/experiment_rq2.yaml \
        [--dry-run] [--resume] [--limit N] [--skip-warmup]

Schedules (spec §13):
  - random      RQ1: questions shuffled within each repetition (seeded)
  - interleaved RQ2: A/B architectures per (question, repetition) slot,
                order shuffled per slot (seeded)
  - round_robin RQ3: all model configs per slot; DEMO configs first

Validity rules wired in: V-01 (refuse to start with active unittest.mock
patches; mocked_services stays []), V-02 (no data augmentation), V-03
(append-only raw log), V-05 (schedule/repetition check in --dry-run).
"""

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import yaml

from lfl_eval import env
from lfl_eval.instrumentation import (install, no_active_mock_patches,
                                      restore)

SCHEMA_VERSION = "1.0"
HARNESS_VERSION = "0.5.1"  # + per-call model attribution, wall-clock timeout


# ---------------------------------------------------------------------------
# Config / question loading
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_experiment_config(path: Path) -> dict:
    config = yaml.safe_load(Path(path).read_text())
    required = ["experiment_id", "models", "architectures", "repetitions"]
    missing = [k for k in required if k not in config]
    if ("scenarios" not in config and "tiers" not in config
            and "question_ids" not in config):
        missing.append("scenarios|tiers|question_ids")
    if missing:
        raise SystemExit(f"config {path}: missing keys {missing}")
    return config


# RQ3 tier -> (scenario, tier) selection per spec §13:
# T1=S1, T2=S2, T3=S3 (chart), T3-text=S3 with the image suppressed,
# T4=S5. NOTE: spec §8.1 also lists S6 under tier T4, but §13 defines the
# RQ3 T4 workload as the S5 questions (5 tiers x 5 questions = 25);
# this mapping follows §13.
TIER_SELECTION = {
    "T1": ("S1", None),
    "T2": ("S2", None),
    "T3": ("S3", "T3"),
    "T3-text": ("S3", "T3-text"),
    "T4": ("S5", None),
}


def select_questions(config: dict) -> list:
    """Questions from the bank matching the config's scenarios or tiers.

    ``tiers`` takes precedence (RQ3); it maps tier names to the §13
    workload definition rather than the raw bank ``tier`` field, because
    the T3/T3-text pair shares scenario S3 and the bank also marks the
    S6 questions as T4.
    """
    bank = yaml.safe_load((env.QUESTIONS_DIR / "question_bank.yaml")
                          .read_text())
    if config.get("question_ids"):
        # Explicit ids (live-verify configs): pick in the given order,
        # highest precedence, so a verify session can exercise chosen
        # tiers/questions without running a full tier workload.
        by_id = {q["id"]: q for q in bank}
        missing = [i for i in config["question_ids"] if i not in by_id]
        if missing:
            raise SystemExit(f"question_ids not in bank: {missing}")
        return [by_id[i] for i in config["question_ids"]]
    if config.get("tiers"):
        questions = []
        for tier in config["tiers"]:
            scenario, exact_tier = TIER_SELECTION[tier]
            matching = [q for q in bank if q.get("scenario") == scenario
                        and (exact_tier is None
                             or q.get("tier") == exact_tier)]
            if not matching:
                raise SystemExit(f"no questions for tier {tier}")
            questions.extend(matching)
        label = f"tiers {config['tiers']}"
    else:
        scenarios = set(config["scenarios"])
        # The T3-text control shares scenario S3 with T3 and is reserved
        # for RQ3; scenario-based selection (RQ1/RQ2) excludes it.
        questions = [q for q in bank if q.get("scenario") in scenarios
                    and q.get("tier") != "T3-text"]
        label = f"scenarios {sorted(scenarios)}"
    if not questions:
        raise SystemExit(f"no questions match {label}")
    return questions


def model_entries(config: dict) -> list:
    """Resolved model entries (id -> models.yaml record)."""
    models_cfg = env.load_models_config()
    by_id = {m["id"]: m for m in models_cfg["models"]}
    entries = []
    for model_id in config["models"]:
        if model_id not in by_id:
            raise SystemExit(f"model {model_id} not in configs/models.yaml")
        entries.append(by_id[model_id])
    # DEMO configs first within every slot (spec §13)
    status = {m["id"]: str(m.get("status", "")).lower()
              for m in models_cfg["models"]}
    entries.sort(key=lambda m: (0 if status[m["id"]] == "demo" else 1,
                                config["models"].index(m["id"])))
    return entries


# ---------------------------------------------------------------------------
# Schedule construction
# ---------------------------------------------------------------------------

def build_schedule(config: dict, questions: list, models: list) -> list:
    """Deterministic run list given the config seed.

    Each entry: {model_id, architecture, question, repetition, index}.
    """
    order = config.get("order", "interleaved")
    seed = config.get("seed", 0)
    repetitions = int(config["repetitions"])
    architectures = list(config["architectures"])
    rng = random.Random(seed)

    schedule = []

    def add(model_id, arch, question, rep):
        schedule.append({"model_id": model_id, "architecture": arch,
                         "question": question, "repetition": rep})

    if order == "round_robin":
        # RQ3: every (question, rep) slot runs all model configs,
        # DEMO-first order, rotated by one per slot so each config gets
        # an equal share of earlier/later positions.
        slots = []
        for rep in range(1, repetitions + 1):
            for question in questions:
                slots.append((question, rep))
        rng.shuffle(slots)
        for i, (question, rep) in enumerate(slots):
            n = len(models)
            rotated = models[i % n:] + models[:i % n]
            for model in rotated:
                add(model["id"], architectures[0], question, rep)
    elif order == "interleaved":
        # RQ2: A/B per slot, order shuffled per slot
        slots = [(q, rep) for rep in range(1, repetitions + 1)
                 for q in questions]
        for question, rep in slots:
            archs = list(architectures)
            rng.shuffle(archs)
            for arch in archs:
                # single config in RQ2: the primary model
                for model in models:
                    add(model["id"], arch, question, rep)
    elif order == "random":
        # RQ1: questions shuffled within each repetition (seeded)
        for rep in range(1, repetitions + 1):
            rep_questions = list(questions)
            rng.shuffle(rep_questions)
            for question in rep_questions:
                for model in models:
                    for arch in architectures:
                        add(model["id"], arch, question, rep)
    else:
        raise SystemExit(f"unknown order '{order}'")

    for index, entry in enumerate(schedule):
        entry["index"] = index
    return schedule


def resume_keys(runs_path: Path) -> set:
    """(model_id, architecture, question_id, repetition) already logged."""
    keys = set()
    if not runs_path.exists():
        return keys
    with open(runs_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("warmup"):
                continue
            keys.add((rec.get("config", {}).get("model_id"),
                      rec.get("architecture"),
                      rec.get("question_id"),
                      rec.get("repetition")))
    return keys


def entry_key(entry: dict) -> tuple:
    return (entry["model_id"], entry["architecture"],
            entry["question"]["id"], entry["repetition"])


# ---------------------------------------------------------------------------
# Manifest (spec V-04)
# ---------------------------------------------------------------------------

def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=env.REPO_ROOT,
            text=True).strip()
    except Exception:
        return "unknown"


def pip_freeze() -> str:
    try:
        return subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"], text=True).strip()
    except Exception:
        return "unknown"


def models_snapshot(endpoint: str) -> dict:
    api_key = os.getenv("IDUN_API_KEY", "")
    url = endpoint.rstrip("/") .replace("/v1", "") + "/v1/models"
    request = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return {"url": url, "status": response.status,
                    "body": json.loads(response.read())}
    except Exception as e:
        return {"url": url, "error": str(e)[:300]}


def write_manifest(exp_dir: Path, config_path: Path, config: dict,
                   start: bool = True, n_runs: int = 0) -> None:
    models_cfg = env.load_models_config()
    manifest = {
        "experiment_id": config["experiment_id"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "harness_version": HARNESS_VERSION,
        "schema_version": SCHEMA_VERSION,
        "git_commit": git_commit(),
        "host": platform.node(),
        "python": sys.version.split()[0],
        "config_file": str(config_path),
        "config_sha256": sha256_file(config_path),
        "question_bank_sha256": sha256_file(env.QUESTIONS_DIR
                                            / "question_bank.yaml"),
        "chart_manifest_sha256": sha256_file(env.REFERENCE_CHARTS_DIR
                                             / "manifest.json"),
        "models_config": models_cfg,
        "models_snapshot": models_snapshot(models_cfg["endpoint"]),
        "pip_freeze": pip_freeze(),
    }
    if not start:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        manifest["n_runs"] = n_runs
    (exp_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


# ---------------------------------------------------------------------------
# Run record (spec §10)
# ---------------------------------------------------------------------------

def build_record(recorder, question: dict, entry: dict, config: dict,
                 model: dict, run_result: dict, evaluation: dict,
                 response_clean: str, response_excerpt: str) -> dict:
    now = datetime.now(timezone.utc).isoformat()
    expected_stages = question.get("expected_stages") or []
    stages = evaluation["stages"]
    all_success = all(s["status"] == "success"
                      for s in stages if s["expected"])
    completed = (not run_result["timeout"]
                 and run_result["exception"] is None
                 and all_success)
    from lfl_eval.stages import derived_block
    derived = derived_block(recorder, response_clean,
                            evaluation.get("grounding", []),
                            run_result["latency_s"])
    response_sha1 = hashlib.sha1(response_clean.encode()).hexdigest()
    rq_tags = (config.get("rq_tags") or {}).get(entry["architecture"],
                                               config.get("rq", []))
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": config["experiment_id"],
        "run_id": recorder.run_id,
        "timestamp_start": now,
        "git_commit": git_commit(),
        "harness_version": HARNESS_VERSION,
        "host": platform.node(),
        "rq": rq_tags,
        "architecture": entry["architecture"],
        "config": {
            "model_id": model["id"],
            "model": model["model"],
            "deployment": model.get("status"),
            "temperature": float(os.getenv("TEMPERATURE", 0)),
            "max_tokens": os.getenv("LLM_MAX_TOKENS"),
            "endpoint": os.getenv("LLM_BASE_URL"),
        },
        "scenario": question.get("scenario"),
        "tier": question.get("tier"),
        "complexity": question.get("complexity"),
        "question_id": question["id"],
        "question": question["question"],
        "source_filter": question.get("source_filter"),
        "repetition": entry["repetition"],
        "warmup": False,
        "schedule_index": entry["index"],
        "mocked_services": [],
        "routing": recorder.routing,
        "stages": stages,
        "grounding": evaluation.get("grounding", []),
        "tool_calls": recorder.tool_calls,
        "llm_calls": recorder.llm_calls,
        "outcome": {
            "completed": completed,
            "timeout": run_result["timeout"],
            "exception": (str(run_result["exception"])[:300]
                          if run_result["exception"] else None),
            "failure_type": evaluation["failure_type"],
            "latency_total_s": round(run_result["latency_s"], 3),
            "response_chars": len(response_clean),
            "response_sha1": response_sha1,
        },
        "derived": derived,
        "response_excerpt": response_excerpt,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _prepare_env_for_run(entry: dict) -> None:
    """Per-run env: image suppression for the T3-text control (§8.1)."""
    question = entry["question"]
    is_text_control = (question.get("tier") == "T3-text"
                       or question["id"].endswith("-text"))
    if is_text_control:
        os.environ["LFL_DISABLE_IMAGE"] = "1"
    else:
        os.environ.pop("LFL_DISABLE_IMAGE", None)


def _response_clean(raw: str) -> str:
    from utils.llm_config import strip_reasoning
    return strip_reasoning(raw or "")[0]


def run_session(config_path: Path, config: dict, schedule: list,
                models_by_id: dict, runs_path: Path,
                dry_run: bool, skip_warmup: bool) -> None:
    from lfl_eval.runners.multi_agent import build_agent, run_multi_agent
    from lfl_eval.runners.single_agent import run_single_agent
    from lfl_eval import stages as stages_mod
    # config_path kept in signature for symmetry; not used inside

    timeout_s = int(config.get("timeout_s", 300))
    agent_cache = {}
    current_model_id = None
    models_cfg = env.load_models_config()

    def get_agent(entry):
        nonlocal current_model_id
        if current_model_id != entry["model_id"]:
            # switch model env + rebuild the orchestrator (outside timing)
            agent_cache.clear()
            current_model_id = entry["model_id"]
        if entry["architecture"] == "multi_agent":
            if "multi" not in agent_cache:
                agent_cache["multi"] = build_agent()
            return agent_cache["multi"]
        return None

    def execute(entry, warmup=False):
        model = models_by_id[entry["model_id"]]
        # Re-assert the model env before EVERY run: fresh per-call LLMs
        # (cypher, vision) read CHAT_MODEL at call time, and a stray
        # load_dotenv(override=True) from a previous run must not leak in.
        env.select_model(model["model"], models_cfg["endpoint"],
                         models_cfg.get("defaults", {}))
        get_agent(entry)
        _prepare_env_for_run(entry)
        question = entry["question"]
        if entry["architecture"] == "multi_agent":
            result = run_multi_agent(agent_cache["multi"], question,
                                     timeout_s=timeout_s)
            result.setdefault("n_invalid_tool_calls", 0)
            result.setdefault("step_limit", False)
        else:
            result = run_single_agent(question, timeout_s=timeout_s)
        clean = _response_clean(result["response"])
        evaluation = stages_mod.evaluate_stages(
            question, result["recorder"], result["response"],
            architecture=entry["architecture"],
            response_clean=clean,
            n_invalid_tool_calls=result.get("n_invalid_tool_calls", 0),
            timeout=result["timeout"],
            step_limit=result.get("step_limit", False),
            exception=result["exception"])
        return model, result, clean, evaluation

    # --- warm-up runs (spec §13: 1 discarded warm-up per config/arch) -----
    if not dry_run and not skip_warmup:
        warmup_question = schedule[0]["question"]
        pairs = []
        for model_id in config["models"]:
            for arch in config["architectures"]:
                if (model_id, arch) not in pairs:
                    pairs.append((model_id, arch))
        for model_id, arch in pairs:
            entry = {"model_id": model_id, "architecture": arch,
                     "question": warmup_question, "repetition": 0,
                     "index": -1}
            print(f"[warmup] {model_id} / {arch} ...", flush=True)
            try:
                execute(entry, warmup=True)
            except Exception as e:
                print(f"[warmup] failed: {e}", flush=True)

    # --- main schedule ------------------------------------------------------
    with open(runs_path, "a") as log_file:
        for entry in schedule:
            label = (f"{entry['model_id']:<11} {entry['architecture']:<12} "
                     f"{entry['question']['id']:<12} rep{entry['repetition']}")
            if dry_run:
                print(f"  [dry] {label}")
                continue
            t_start = datetime.now(timezone.utc)
            try:
                model, result, clean, evaluation = execute(entry)
            except Exception as e:
                print(f"✗ {label} — harness error: {e}", flush=True)
                continue
            record = build_record(result["recorder"], entry["question"],
                                   entry, config, model, result,
                                   evaluation, clean,
                                   clean[:1000])
            log_file.write(json.dumps(record, default=str) + "\n")
            log_file.flush()
            os.fsync(log_file.fileno())
            outcome = record["outcome"]
            status = "completed" if outcome["completed"] else (
                outcome["failure_type"] or "incomplete")
            print(f"[{entry['index'] + 1}/{len(schedule)}] {label} — "
                  f"{status} — {outcome['latency_total_s']:.1f}s "
                  f"(llm {record['derived']['n_llm_calls']} calls, "
                  f"{record['derived']['completion_tokens']} tok)", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True,
                        help="experiment config YAML path")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the schedule and checks, write nothing")
    parser.add_argument("--resume", action="store_true",
                        help="skip runs already present in runs.jsonl")
    parser.add_argument("--limit", type=int, default=None,
                        help="run only the first N schedule entries")
    parser.add_argument("--skip-warmup", action="store_true",
                        help="skip the discarded warm-up runs")
    args = parser.parse_args(argv)

    config_path = Path(args.config).resolve()
    config = load_experiment_config(config_path)
    questions = select_questions(config)
    models = model_entries(config)
    models_by_id = {m["id"]: m for m in models}

    # V-01: refuse to start if unittest.mock patches are active
    if not no_active_mock_patches():
        raise SystemExit("V-01 violation: active unittest.mock patches — "
                         "refusing to start")

    schedule = build_schedule(config, questions, models)
    if args.limit:
        schedule = schedule[:args.limit]

    exp_dir = env.RESULTS_DIR / "raw" / config["experiment_id"]
    runs_path = exp_dir / "runs.jsonl"

    if args.resume and not args.dry_run:
        done = resume_keys(runs_path)
        before = len(schedule)
        schedule = [e for e in schedule if entry_key(e) not in done]
        print(f"--resume: {before - len(schedule)} runs already logged, "
              f"{len(schedule)} to go", flush=True)

    expected = (len(questions) * int(config["repetitions"])
                * len(models) * len(config["architectures"]))
    print(f"Experiment {config['experiment_id']}")
    print(f"  config:    {config_path.name} "
          f"(sha256 {sha256_file(config_path)[:12]}…)")
    print(f"  questions: {len(questions)} scenarios "
          f"{sorted(set(q['scenario'] for q in questions))}")
    print(f"  models:    {[m['id'] for m in models]}")
    print(f"  archs:     {config['architectures']}")
    print(f"  schedule:  {len(schedule)} runs "
          f"(full experiment: {expected})")
    print(f"  output:    {runs_path}")
    print(f"  V-01 (no mock patches): "
          f"{'OK' if no_active_mock_patches() else 'VIOLATION'}")

    if args.dry_run:
        for entry in schedule[:50]:
            print(f"  [dry] {entry['model_id']:<11} "
                  f"{entry['architecture']:<12} "
                  f"{entry['question']['id']:<12} rep{entry['repetition']}")
        if len(schedule) > 50:
            print(f"  ... ({len(schedule) - 50} more)")
        return 0

    exp_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(exp_dir, config_path, config, start=True)

    # Deterministic chart exports for every run (spec §6 C5)
    os.environ["LFL_CHART_CACHE_DIR"] = str(env.REFERENCE_CHARTS_DIR)

    # install() imports the agent modules (warm imports, before any
    # select_model call) and applies the class-level instrumentation once
    install()

    session_start = datetime.now(timezone.utc)
    print(f"Session start: {session_start.isoformat()}", flush=True)
    try:
        run_session(config_path, config, schedule, models_by_id, runs_path,
                    dry_run=False, skip_warmup=args.skip_warmup)
    finally:
        restore()
        session_end = datetime.now(timezone.utc)
        n_runs = sum(1 for _ in open(runs_path)) if runs_path.exists() else 0
        write_manifest(exp_dir, config_path, config, start=False,
                       n_runs=n_runs)
        print(f"Session end:   {session_end.isoformat()} "
              f"({(session_end - session_start).total_seconds():.0f}s, "
              f"{n_runs} runs logged)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
