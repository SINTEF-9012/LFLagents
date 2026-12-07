"""Build the reference charts + manifest.json (spec §7.1, §8.2).

Renders one chart per (component, time_range) pair referenced in the
question bank, through the exact code path experiments use (spec §6 C5):
CHART_SCALE=1 and LFL_CHART_CACHE_DIR=reference_charts/, so experiment-time
chart_render calls hit the cache and produce byte-identical PNGs.

Usage (from the lfl_eval/ folder):

    python -m lfl_eval.chart_cache --build
"""

import argparse
import hashlib
import json
import os
import shutil
import struct
from datetime import datetime
from pathlib import Path

from lfl_eval import env


def _png_px(path: Path):
    """Read the width/height from a PNG's IHDR chunk."""
    with open(path, "rb") as f:
        header = f.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"not a valid PNG: {path}")
    width, height = struct.unpack(">II", header[16:24])
    return width, height


def chart_jobs() -> dict:
    """chart_ref -> (component, time_range) from the question bank."""
    import yaml

    with open(env.QUESTIONS_DIR / "question_bank.yaml") as f:
        questions = yaml.safe_load(f)

    jobs = {}
    for q in questions:
        ref = q.get("chart_ref")
        if ref:
            jobs[ref] = (q["expected_components"][0], q["time_range"])
    return jobs


def build() -> None:
    env.setup()  # src/ on sys.path for the agents import (first call only)
    out_dir = env.EVAL_ROOT / "reference_charts"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Exactly the experiment-time chart settings (spec §6 C5)
    os.environ["CHART_SCALE"] = "1"
    os.environ["LFL_CHART_CACHE_DIR"] = str(out_dir)

    from agents.analytics_agent import AnalyticsAgent

    agent = AnalyticsAgent()
    manifest = {}

    for ref, (component, time_range) in sorted(chart_jobs().items()):
        start = datetime.fromisoformat(time_range[0])
        end = datetime.fromisoformat(time_range[1])

        data = agent.load_component_data([component], time_range=(start, end))
        df = data.get(component)
        if df is None or df.empty:
            raise SystemExit(
                f"{ref}: no data loaded for {component} "
                f"{start:%Y-%m-%d %H:%M}..{end:%H:%M}"
            )

        # Renders into the chart cache (reuses an existing PNG if present)
        cache_path = agent._save_chart_for_llm(component, df, (start, end))
        if not cache_path or not Path(cache_path).exists():
            raise SystemExit(f"{ref}: chart render failed for {component}")

        # Publish under the chart_ref name and record the manifest entry
        dest = out_dir / f"{ref}.png"
        shutil.copyfile(cache_path, dest)
        with open(dest, "rb") as f:
            sha1 = hashlib.sha1(f.read()).hexdigest()
        manifest[ref] = {
            "file": dest.name,
            "sha1": sha1,
            "component": component,
            "time_range": [time_range[0], time_range[1]],
            "px": list(_png_px(dest)),
        }
        print(f"  {ref}: {manifest[ref]['px'][0]}x{manifest[ref]['px'][1]} "
              f"sha1={sha1[:12]}")

    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(f"Wrote {manifest_path} ({len(manifest)} charts)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true",
                        help="Render all reference charts + manifest.json")
    args = parser.parse_args()
    if not args.build:
        parser.error("nothing to do (use --build)")
    build()


if __name__ == "__main__":
    main()
