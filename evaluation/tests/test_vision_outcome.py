"""Offline tests for the exposed vision-call outcome (spec §6 C6).

AnalyticsAgent.query results carry image_sent / image_path /
image_fallback_reason; _generate_llm_analysis reports the same info and
never changes the user-visible text.
"""

import pandas as pd

import agents.analytics_agent as analytics_module
from agents.analytics_agent import AnalyticsAgent

PNG_BYTES = b"\x89PNG fake chart bytes"


def test_analysis_with_chart_reports_image_sent(tmp_path, monkeypatch):
    agent = AnalyticsAgent()
    chart = tmp_path / "factory.png"
    chart.write_bytes(PNG_BYTES)
    monkeypatch.setattr(
        analytics_module,
        "generate_comprehensive_process_explanation",
        lambda *args, **kwargs: "vision analysis text",
    )

    text, info = agent._generate_llm_analysis(
        str(chart), "summary", "query", "FACTORY"
    )

    assert text == "vision analysis text"
    assert info["image_sent"] is True
    assert info["image_path"] == str(chart)
    assert info["fallback_reason"] is None


def test_analysis_without_chart_reports_fallback_reason():
    agent = AnalyticsAgent()

    text, info = agent._generate_llm_analysis(None, "summary text", "query", "VGR")

    assert info["image_sent"] is False
    assert info["image_path"] is None
    assert info["fallback_reason"] == "no_chart_generated"
    assert "summary text" in text


def test_analysis_with_missing_chart_file_reports_fallback_reason():
    agent = AnalyticsAgent()

    text, info = agent._generate_llm_analysis(
        "/nonexistent/chart.png", "summary text", "query", "VGR"
    )

    assert info["image_sent"] is False
    assert info["fallback_reason"] == "chart_file_missing"


def test_query_result_carries_image_info(tmp_path, monkeypatch):
    agent = AnalyticsAgent()
    chart = tmp_path / "factory.png"
    chart.write_bytes(PNG_BYTES)
    df = pd.DataFrame({"vgr_status_code": [1, 2], "hbw_status_code": [1, 1]})

    # Stub data loading, chart saving and the vision LLM call
    def fake_load(components, time_range=None, *args, **kwargs):
        agent.loaded_data["FACTORY"] = df
        return {"FACTORY": df}

    agent.load_component_data = fake_load
    agent._save_chart_for_llm = lambda component, data, time_range=None: str(chart)
    monkeypatch.setattr(
        analytics_module,
        "generate_comprehensive_process_explanation",
        lambda *args, **kwargs: "vision analysis text",
    )

    result = agent.query(
        "analyze the factory activity on 2/12/2022 from 14:00 to 14:30"
    )

    assert result["success"] is True
    assert result["query_type"] == "process_analysis"
    assert result["image_sent"] is True
    assert result["image_path"] == str(chart)
    assert result["llm_analysis"] == "vision analysis text"
