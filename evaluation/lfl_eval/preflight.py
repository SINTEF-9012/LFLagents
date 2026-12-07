"""Pre-flight checks for the LFL evaluation harness (spec §4.3).

Every check must pass before any experiment run. Run from lfl_eval:

    python -m lfl_eval.preflight

Checks (spec §4.3):
    IDUN         GET /v1/models returns 200 and lists all five model IDs
    Neo4j        RETURN 1 works, the vector index exists, node count > 0
                 for source uc1
    SINDIT       get_token() succeeds and kg/node_types returns non-empty JSON
    Factory data all CSVs referenced in utils/ts_preprocessing.py exist
    Chart export kaleido can write a PNG
    Embeddings   the configured embedding model embeds and its dimension
                 matches the vectors stored in the index
"""

import os
import tempfile
import time
import traceback

from lfl_eval import env

env.setup()


class CheckResult:
    def __init__(self, name, ok, details="", error=None):
        self.name = name
        self.ok = ok
        self.details = details
        self.error = error

    def __str__(self):
        status = "PASS" if self.ok else "FAIL"
        text = f"[{status}] {self.name}"
        if self.details:
            text += f" - {self.details}"
        if self.error:
            text += f"\n         {self.error}"
        return text


def check_idun() -> CheckResult:
    import requests
    import yaml

    with open(env.CONFIGS_DIR / "models.yaml") as f:
        config = yaml.safe_load(f)
    endpoint = config["endpoint"].rstrip("/")
    api_key = env.get(config["api_key_env"])
    expected = [m["model"] for m in config["models"]]

    if not api_key:
        return CheckResult("IDUN", False, f"{config['api_key_env']} not set in .env")

    response = requests.get(
        f"{endpoint}/models", headers={"Authorization": f"Bearer {api_key}"}, timeout=60
    )
    if response.status_code != 200:
        return CheckResult("IDUN", False, f"/v1/models returned {response.status_code}",
                           response.text[:200])
    listed = {m.get("id") for m in response.json().get("data", [])}
    missing = [m for m in expected if m not in listed]
    if missing:
        return CheckResult("IDUN", False, f"models missing from endpoint: {missing}")
    return CheckResult("IDUN", True, f"all {len(expected)} configured models listed")


def check_neo4j() -> CheckResult:
    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(
        env.get("NEO4J_URL"), auth=(env.get("NEO4J_USERNAME"), env.get("NEO4J_PASSWORD"))
    )
    try:
        with driver.session() as session:
            session.run("RETURN 1").single()

            vector_indexes = [
                i for i in session.run("SHOW INDEXES").data()
                if i.get("type") == "VECTOR" and i.get("name") == "documents"
            ]
            if not vector_indexes:
                return CheckResult("Neo4j", False, "vector index 'documents' not found")

            problems = []
            count = session.run(
                "MATCH (n {source: 'uc1'}) RETURN count(n) AS c"
            ).single()["c"]
            if count == 0:
                problems.append("no nodes with source='uc1'")
            if problems:
                return CheckResult("Neo4j", False, "; ".join(problems))
        return CheckResult("Neo4j", True, "connected, vector index present, uc1 nodes > 0")
    finally:
        driver.close()


def check_sindit() -> CheckResult:
    from utils.sindit_api import get_token, query_get_api

    token = get_token()
    if not token:
        return CheckResult("SINDIT", False, "get_token() returned no token")

    node_types = query_get_api("kg/node_types")
    if not node_types:
        return CheckResult("SINDIT", False, "kg/node_types returned empty JSON")
    return CheckResult("SINDIT", True, f"token ok, {len(node_types)} node types")


def check_factory_data() -> CheckResult:
    from utils.ts_preprocessing import FACTORY_COMPONENT_CONFIG, FACTORY_DIR

    referenced = sorted({
        csv for entry in FACTORY_COMPONENT_CONFIG.values() for csv in entry["files"]
    })
    missing = [csv for csv in referenced if not (env.REPO_ROOT / FACTORY_DIR / csv).exists()]

    if missing:
        return CheckResult("Factory data", False,
                           f"{len(referenced) - len(missing)}/{len(referenced)} CSVs present; "
                           f"missing: {missing}")
    return CheckResult("Factory data", True, f"all {len(referenced)} referenced CSVs present")


def check_chart_export() -> CheckResult:
    import plotly.graph_objects as go

    figure = go.Figure(data=[go.Scatter(x=[1, 2, 3], y=[1, 4, 9])])
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "chart.png")
        # no engine= kwarg: plotly 6 + kaleido v1 select the engine themselves
        figure.write_image(path, format="png")
        size = os.path.getsize(path)
    if size == 0:
        return CheckResult("Chart export", False, "kaleido wrote an empty PNG")
    return CheckResult("Chart export", True, f"kaleido wrote a {size}-byte PNG")


def check_embeddings() -> CheckResult:
    from utils.neo4j_connection import embedding_model, graph

    vector = embedding_model.embed_query("pre-flight embedding dimension check")
    dims = graph.query(
        "MATCH (n:Document) WHERE n.embedding IS NOT NULL "
        "RETURN DISTINCT size(n.embedding) AS dim"
    )
    if not dims:
        return CheckResult("Embeddings", False, "no stored embeddings in the index")
    stored = [d["dim"] for d in dims]
    if len(vector) not in stored:
        return CheckResult("Embeddings", False,
                           f"model dim {len(vector)} != stored index dim {stored} "
                           "(run src/rebuild_vector_index.py)")
    if len(stored) > 1:
        return CheckResult("Embeddings", False,
                           f"mixed dimensions in index: {stored} "
                           "(run src/rebuild_vector_index.py)")
    return CheckResult("Embeddings", True,
                       f"model dim matches stored index ({len(vector)})")


CHECKS = [
    ("IDUN", check_idun),
    ("Neo4j", check_neo4j),
    ("SINDIT", check_sindit),
    ("Factory data", check_factory_data),
    ("Chart export", check_chart_export),
    ("Embeddings", check_embeddings),
]


def main() -> int:
    print("LFL evaluation pre-flight checks (spec §4.3)\n")
    results = []
    for name, check in CHECKS:
        start = time.perf_counter()
        try:
            result = check()
        except Exception as exc:  # report, don't crash the other checks
            result = CheckResult(name, False, "check raised an exception",
                                 "".join(traceback.format_exception_only(type(exc), exc)).strip())
        duration = time.perf_counter() - start
        print(f"{result}  ({duration:.1f}s)")
        results.append(result)
        print()

    passed = sum(1 for r in results if r.ok)
    print(f"{passed}/{len(results)} checks passed")
    if passed < len(results):
        print("\nDo not start experiment runs until every check passes (spec §4.3).")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
