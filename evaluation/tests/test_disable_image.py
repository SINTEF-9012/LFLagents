"""Offline tests for the T3-text image suppression (spec §8.1).

With LFL_DISABLE_IMAGE=1 the vision call is never made even when a chart
file exists, and the fallback reason is "disabled_by_env".
"""

import agents.analytics_agent as analytics_module
from agents.analytics_agent import AnalyticsAgent

PNG_BYTES = b"\x89PNG fake chart bytes"


def test_env_flag_suppresses_existing_chart(tmp_path, monkeypatch):
    agent = AnalyticsAgent()
    chart = tmp_path / "factory.png"
    chart.write_bytes(PNG_BYTES)
    monkeypatch.setenv("LFL_DISABLE_IMAGE", "1")
    monkeypatch.setattr(
        analytics_module,
        "generate_comprehensive_process_explanation",
        lambda *args, **kwargs: "should not be called",
    )

    text, info = agent._generate_llm_analysis(
        str(chart), "summary text", "query", "FACTORY"
    )

    assert info["image_sent"] is False
    # the chart was rendered but not sent: image_path keeps the file
    assert info["image_path"] == str(chart)
    assert info["fallback_reason"] == "disabled_by_env"
    # the analysis falls back to the data summary
    assert "summary text" in text


def test_env_flag_wins_over_missing_chart(monkeypatch):
    agent = AnalyticsAgent()
    monkeypatch.setenv("LFL_DISABLE_IMAGE", "1")

    text, info = agent._generate_llm_analysis(
        None, "summary text", "query", "VGR")

    assert info["image_sent"] is False
    assert info["fallback_reason"] == "disabled_by_env"


def test_without_env_flag_chart_is_sent(tmp_path, monkeypatch):
    agent = AnalyticsAgent()
    chart = tmp_path / "factory.png"
    chart.write_bytes(PNG_BYTES)
    monkeypatch.delenv("LFL_DISABLE_IMAGE", raising=False)
    monkeypatch.setattr(
        analytics_module,
        "generate_comprehensive_process_explanation",
        lambda *args, **kwargs: "vision analysis text",
    )

    text, info = agent._generate_llm_analysis(
        str(chart), "summary", "query", "FACTORY")

    assert info["image_sent"] is True
    assert info["fallback_reason"] is None
    assert text == "vision analysis text"
