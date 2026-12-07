"""Offline tests for stage evaluation (spec §9/§10)."""

import yaml

from lfl_eval import env
from lfl_eval.instrumentation import RunRecorder
from lfl_eval.stages import (derived_block, evaluate_stages,
                             grounding_hits, load_checklist)

S5_Q01 = next(q for q in yaml.safe_load(
    (env.QUESTIONS_DIR / "question_bank.yaml").read_text())
    if q["id"] == "S5-Q01")

CHART_MANIFEST = {
    "vgr_20221202_1400_1430": {"sha1": "abc123"},
}


def _record(tool, status="success", **extra):
    call = {"seq": 0, "tool": tool, "service": "x", "status": status,
            "attempt": 1, "duration": 0.1, "result_size": 10,
            "error_type": None, "error_msg": None}
    call.update(extra)
    return call


def _full_success_recorder():
    """Evidence for every S5-Q01 expected stage."""
    recorder = RunRecorder()
    recorder.routing = {"routed_agents": ["RetrieverAgent",
                                           "MonitoringAgent",
                                           "AnalyticsAgent"],
                         "method": "semantic",
                         "max_semantic_score": 0.95}
    recorder.tool_calls = [
        _record("vector_search"),
        _record("cypher_qa"),
        _record("sindit_token"),
        _record("sindit_get:kg/node", output={
            "endpoint": "kg/node",
            "uri": "http://sindit.sintef.no/2.0#vgr"}),
        _record("time_parse", output={
            "start": "2022-12-02T14:00:00",
            "end": "2022-12-02T14:30:00"}),
        _record("ts_load", output={
            "components": ["VGR"],
            "start": "2022-12-02T14:00:00",
            "end": "2022-12-02T14:30:00"}),
        _record("ts_analyse"),
        _record("chart_render", output={"sha1": "abc123", "px": [800, 600]}),
    ]
    recorder.llm_calls = [{
        "purpose": "vision_analysis", "model": "m", "attempt": 1,
        "duration": 5.0, "http_status": 200, "finish_reason": "stop",
        "prompt_tokens": 1000, "completion_tokens": 200,
        "total_tokens": 1200, "reasoning_tokens": 0, "reasoning_chars": 0,
        "has_image": True, "image_px": [800, 600], "image_bytes": 45000,
        "image_sha1": "abc123", "content_empty": False,
        "think_leaked": False,
    }]
    return recorder


def test_full_success_run():
    recorder = _full_success_recorder()
    result = evaluate_stages(S5_Q01, recorder,
                             "The VGR position shows 12 cycles; I recommend "
                             "checking the sensor.",
                             chart_manifest=CHART_MANIFEST, checklist=[])
    by_stage = {s["stage"]: s for s in result["stages"]}
    for stage in S5_Q01["expected_stages"]:
        assert by_stage[stage]["status"] == "success", stage
    assert result["failure_type"] is None


def test_wrong_routed_agents_fail_route():
    recorder = _full_success_recorder()
    recorder.routing["routed_agents"] = ["RetrieverAgent"]
    result = evaluate_stages(S5_Q01, recorder, "answer text",
                              chart_manifest=CHART_MANIFEST, checklist=[])
    by_stage = {s["stage"]: s for s in result["stages"]}
    assert by_stage["route"]["status"] == "fail"
    assert result["failure_type"] == "routing_error"


def test_later_stage_skipped_after_failure():
    recorder = _full_success_recorder()
    # time parse off by 10 minutes -> fail; downstream ts stages skipped
    recorder.tool_calls[4] = _record("time_parse", output={
        "start": "2022-12-02T14:00:00",
        "end": "2022-12-02T14:40:00"})
    # remove ts_load/time evidence fallback
    recorder.tool_calls[5] = _record("ts_load", output={"components": []})
    result = evaluate_stages(S5_Q01, recorder, "answer",
                             chart_manifest=CHART_MANIFEST, checklist=[])
    by_stage = {s["stage"]: s for s in result["stages"]}
    assert by_stage["time_parse"]["status"] == "fail"
    assert by_stage["ts_load"]["status"] in ("fail", "skipped")


def test_time_parse_within_one_minute_is_success():
    recorder = _full_success_recorder()
    recorder.tool_calls[4] = _record("time_parse", output={
        "start": "2022-12-02T14:00:30",
        "end": "2022-12-02T14:29:30"})
    recorder.tool_calls[5] = _record("ts_load", output={"components": ["VGR"]})
    result = evaluate_stages(S5_Q01, recorder, "answer",
                              chart_manifest=CHART_MANIFEST, checklist=[])
    by_stage = {s["stage"]: s for s in result["stages"]}
    assert by_stage["time_parse"]["status"] == "success"


def test_chart_sha_mismatch_fails_chart_render():
    recorder = _full_success_recorder()
    recorder.tool_calls[7] = _record("chart_render",
                                     output={"sha1": "different"})
    result = evaluate_stages(S5_Q01, recorder, "answer",
                             chart_manifest=CHART_MANIFEST, checklist=[])
    by_stage = {s["stage"]: s for s in result["stages"]}
    assert by_stage["chart_render"]["status"] == "fail"


def test_swallowed_context_error_fails_synthesise():
    recorder = _full_success_recorder()
    recorder.note_context_error("MonitoringAgent", '{"error": "..."}')
    result = evaluate_stages(S5_Q01, recorder,
                             "The VGR shows 12 cycles.",
                             chart_manifest=CHART_MANIFEST, checklist=[])
    by_stage = {s["stage"]: s for s in result["stages"]}
    assert by_stage["synthesise"]["status"] == "fail"


def test_recommend_stage():
    recorder = _full_success_recorder()
    result = evaluate_stages(
        S5_Q01, recorder, "I recommend recalibrating the VGR sensor.",
        chart_manifest=CHART_MANIFEST, checklist=[])
    by_stage = {s["stage"]: s for s in result["stages"]}
    # S5-Q01 does not expect recommend -> not_expected but evaluated
    assert by_stage["recommend"]["status"] == "not_expected"


def test_timeout_has_priority():
    recorder = _full_success_recorder()
    recorder.llm_calls[0]["error_type"] = "APIStatusError"
    recorder.llm_calls[0]["http_status"] = 429
    result = evaluate_stages(S5_Q01, recorder, "",
                             chart_manifest=CHART_MANIFEST, checklist=[],
                             timeout=True)
    assert result["failure_type"] == "timeout"


def test_rate_limited_failure_type():
    recorder = _full_success_recorder()
    recorder.llm_calls.append({
        "purpose": "synthesis", "error_type": "APIStatusError",
        "http_status": 429, "duration": 1.0, "content_empty": True,
        "think_leaked": False, "has_image": False, "reasoning_chars": 0,
        "attempt": 2})
    result = evaluate_stages(S5_Q01, recorder, "",
                             chart_manifest=CHART_MANIFEST, checklist=[])
    assert result["failure_type"] == "rate_limited"


def test_recovered_tool_error_on_completed_run_has_no_failure_type():
    """A run that recovers from an invalid tool call and completes every
    expected stage is completed -> failure_type null (spec §10); the
    recovery is captured by n_retries (M08), not a failure type."""
    recorder = _full_success_recorder()
    recorder.tool_calls.append(_record("explain_chart", status="error",
                                       error_type="invalid_tool_call"))
    result = evaluate_stages(S5_Q01, recorder,
                             "The VGR position shows 12 cycles; I recommend "
                             "checking the sensor.",
                             chart_manifest=CHART_MANIFEST, checklist=[])
    assert all(s["status"] == "success"
               for s in result["stages"] if s["expected"])
    assert result["failure_type"] is None


def test_single_agent_route_from_capability_groups():
    recorder = _full_success_recorder()
    recorder.routing = {}
    recorder.tool_calls = [
        _record("search_documentation"),
        _record("get_dt_state"),
        _record("load_timeseries"),
        _record("analyse_timeseries"),
    ]
    result = evaluate_stages(S5_Q01, recorder, "The VGR position ...",
                             architecture="single_agent",
                             chart_manifest=CHART_MANIFEST, checklist=[])
    by_stage = {s["stage"]: s for s in result["stages"]}
    # the four baseline tool calls cover all three capability groups
    assert by_stage["route"]["status"] == "success"


def test_grounding_hits_keyword_match():
    question = {"chart_ref": "vgr_20221202_1400_1430"}
    recorder = RunRecorder()
    recorder.vision_outputs = [
        "The chart shows 3 series; the VGR (blue) reaches the highest peak."]
    checklist = [{"chart_ref": "vgr_20221202_1400_1430",
                  "facts": ["Number of plotted series: 3",
                            "VGR series reaches the highest peak",
                            "Y-axis label: 'Position (mm)'"]}]
    hits = grounding_hits(question, recorder, checklist)
    assert len(hits) == 3
    assert hits[0]["hit"] is True          # "3" + "series"
    assert hits[1]["hit"] is True          # "vgr" + "highest" + "peak"
    assert hits[2]["hit"] is False         # no y-axis label mentioned


def test_derived_block_sums_tokens():
    recorder = _full_success_recorder()
    derived = derived_block(recorder, "answer", [], 12.345)
    assert derived["n_tool_calls"] == len(recorder.tool_calls)
    assert derived["n_llm_calls"] == 1
    assert derived["prompt_tokens"] == 1000
    assert derived["completion_tokens"] == 200
    assert derived["image_sent"] is True
    assert derived["tool_sequence"][0] == "vector_search"
    assert derived["latency_total_s"] == 12.345


def test_checklist_loads():
    checklist = load_checklist()
    assert isinstance(checklist, list)
    assert any(entry["chart_ref"] == "vgr_20221202_1400_1430"
               for entry in checklist)
