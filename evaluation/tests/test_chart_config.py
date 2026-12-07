"""Offline tests for chart export configuration (spec §6 C5).

CHART_SCALE makes the export scale configurable; LFL_CHART_CACHE_DIR makes
_save_chart_for_llm reuse a pre-rendered PNG keyed by (component, time
range), so two runs of the same question produce the same image SHA-1.
"""

import hashlib
import os
from datetime import datetime
from types import SimpleNamespace

import pandas as pd

from agents.analytics_agent import AnalyticsAgent
from utils.llm_image_explanation import ChartImageSaver

PNG_BYTES = b"\x89PNG fake chart bytes"


def test_chart_scale_env_overrides_default(monkeypatch):
    monkeypatch.setenv("CHART_SCALE", "1")
    assert ChartImageSaver().scale == 1
    monkeypatch.setenv("CHART_SCALE", "3")
    assert ChartImageSaver().scale == 3


def test_chart_scale_defaults_to_3(monkeypatch):
    monkeypatch.delenv("CHART_SCALE", raising=False)
    assert ChartImageSaver().scale == ChartImageSaver.DEFAULT_SCALE == 3


def _make_agent_with_stubbed_render(monkeypatch, tmp_path):
    """AnalyticsAgent whose chart rendering writes fixed PNG bytes."""
    agent = AnalyticsAgent()

    render_calls = []

    def fake_render(component, data):
        render_calls.append(component)
        return object()  # a stand-in figure

    def fake_save(fig, filepath):
        with open(filepath, "wb") as f:
            f.write(PNG_BYTES)
        return True

    agent._create_chart_by_component = fake_render
    agent._chart_saver = SimpleNamespace(save_chart=fake_save)
    return agent, render_calls


def test_chart_cache_reuses_rendered_png(monkeypatch, tmp_path):
    monkeypatch.setenv("LFL_CHART_CACHE_DIR", str(tmp_path))
    agent, render_calls = _make_agent_with_stubbed_render(monkeypatch, tmp_path)

    time_range = (datetime(2022, 12, 2, 14, 0), datetime(2022, 12, 2, 14, 30))
    df = pd.DataFrame({"vgr_status_code": [1, 2]})

    path1 = agent._save_chart_for_llm("FACTORY", df, time_range)
    path2 = agent._save_chart_for_llm("FACTORY", df, time_range)

    # Same path, byte-identical file, and the chart was only rendered once
    assert path1 == path2
    assert len(render_calls) == 1
    with open(path1, "rb") as f:
        assert hashlib.sha1(f.read()).hexdigest() == hashlib.sha1(PNG_BYTES).hexdigest()


def test_chart_cache_keys_differ_per_time_range(monkeypatch, tmp_path):
    monkeypatch.setenv("LFL_CHART_CACHE_DIR", str(tmp_path))
    agent, render_calls = _make_agent_with_stubbed_render(monkeypatch, tmp_path)

    df = pd.DataFrame({"vgr_status_code": [1, 2]})
    range_a = (datetime(2022, 12, 2, 14, 0), datetime(2022, 12, 2, 14, 30))
    range_b = (datetime(2022, 12, 3, 14, 0), datetime(2022, 12, 3, 14, 30))

    path_a = agent._save_chart_for_llm("FACTORY", df, range_a)
    path_b = agent._save_chart_for_llm("FACTORY", df, range_b)
    assert path_a != path_b
    assert len(render_calls) == 2


def test_no_cache_dir_falls_back_to_timestamped_paths(monkeypatch, tmp_path):
    monkeypatch.delenv("LFL_CHART_CACHE_DIR", raising=False)
    agent, _ = _make_agent_with_stubbed_render(monkeypatch, tmp_path)
    monkeypatch.setattr(agent, "charts_dir", str(tmp_path))

    df = pd.DataFrame({"vgr_status_code": [1, 2]})
    time_range = (datetime(2022, 12, 2, 14, 0), datetime(2022, 12, 2, 14, 30))

    path = agent._save_chart_for_llm("FACTORY", df, time_range)
    assert str(tmp_path) in path  # written to charts_dir, not a cache dir
