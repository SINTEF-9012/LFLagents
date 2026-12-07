"""One-off P3 diagnostic: capture the RAW cypher-generation calls.

The smoke test showed empty generated Cypher for some P3 questions. This
script records, per question, the exact prompt sent to the model and the
raw response (content, reasoning field, finish_reason, usage) BEFORE any
strip_reasoning / extract_cypher processing, so we can tell a model
behavior issue from a harness bug.

Usage (from the lfl_eval/ folder):

    python -m lfl_eval.diagnose_p3 --models D2-qwen

Writes one JSON per (model, question) to results/raw/diagnostics/.
"""

import argparse
import json

from lfl_eval import env

env.setup()

from langchain_core.messages import HumanMessage  # noqa: E402

from lfl_eval.smoke_test import P3_QUESTIONS, _warm_imports  # noqa: E402
from utils.llm_config import strip_reasoning  # noqa: E402


def diagnose_model(entry, config):
    env.select_model(entry["model"], config["endpoint"], config.get("defaults", {}))

    import agents.retriever_agent as retriever_module

    raw_records = []
    RealChain = retriever_module.CypherGenerationChain

    class RecordingChain(RealChain):
        """Same behavior as CypherGenerationChain, but records the raw call."""

        def run(self, *args, **kwargs):
            inputs = args[0] if args and isinstance(args[0], dict) else dict(kwargs)
            values = {
                k: v for k, v in inputs.items() if k in self.prompt.input_variables
            }
            prompt_text = self.prompt.format(**values)
            message = self.llm.invoke([HumanMessage(content=prompt_text)])
            raw_records.append(
                {
                    "prompt_chars": len(prompt_text),
                    "prompt_head": prompt_text[:600],
                    "prompt_tail": prompt_text[-600:],
                    "raw_content": message.content,
                    "additional_kwargs": dict(
                        getattr(message, "additional_kwargs", {}) or {}
                    ),
                    "finish_reason": message.response_metadata.get("finish_reason"),
                    "usage": message.response_metadata.get("token_usage"),
                }
            )
            return strip_reasoning(message.content)[0]

    retriever_module.CypherGenerationChain = RecordingChain
    try:
        tool = retriever_module.Neo4jCypherTool()
        for question in P3_QUESTIONS:
            seen_before = len(raw_records)
            answer = None
            error = None
            try:
                answer = tool.run(question, source_filter="uc1")
            except Exception as e:
                error = f"{type(e).__name__}: {str(e)[:300]}"
            yield question, {
                "question": question,
                "generation_calls": raw_records[seen_before:],
                "final_answer": answer,
                "error": error,
            }
    finally:
        retriever_module.CypherGenerationChain = RealChain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="D2-qwen",
                        help="Comma-separated model ids, or 'all'")
    args = parser.parse_args()

    config = env.load_models_config()
    if args.models == "all":
        entries = config["models"]
    else:
        wanted = [m.strip() for m in args.models.split(",")]
        entries = [e for e in config["models"] if e["id"] in wanted]

    _warm_imports()

    out_dir = env.EVAL_ROOT / "results" / "raw" / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    for entry in entries:
        print(f"\n=== {entry['id']} ({entry['model']}) ===")
        for question, record in diagnose_model(entry, config):
            fname = f"p3_{entry['id']}_{abs(hash(question)) % 10**8}.json"
            out_path = out_dir / fname
            with open(out_path, "w") as f:
                json.dump(record, f, indent=2)
            calls = record["generation_calls"]
            empty = sum(1 for c in calls if not (c["raw_content"] or "").strip())
            print(f"  {question[:50]!r}...")
            print(f"    calls={len(calls)} empty_contents={empty} -> {out_path.name}")
            if record["error"]:
                print(f"    error: {record['error'][:160]}")
            elif record["final_answer"]:
                print(f"    answer: {str(record['final_answer'])[:160]!r}")


if __name__ == "__main__":
    main()
