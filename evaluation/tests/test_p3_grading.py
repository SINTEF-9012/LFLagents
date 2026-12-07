"""Offline tests for the P3 pass condition (spec Phase 2).

P3 passes when valid Cypher executes without error — answer quality is
not graded here. GraphSpy only observes the real graph; it never stands
in for it.
"""

from lfl_eval.smoke_test import make_graph_spy, p3_question_passed


def test_question_passes_when_cypher_executed_without_error():
    assert p3_question_passed(["MATCH (n) RETURN n"], None) is True


def test_question_fails_when_no_cypher_executed():
    # Empty/nulled query: the Cypher validator rejected the statement
    assert p3_question_passed([], None) is False
    assert p3_question_passed(["", "  "], None) is False


def test_question_fails_on_execution_error_even_if_cypher_ran():
    assert p3_question_passed(["MATCH (n) RETURN n"], "BadRequestError: ...") is False


def test_graph_spy_delegates_and_records():
    class FakeGraph:
        structured_schema = {"relationships": []}

        def query(self, q, **kwargs):
            return [{"n": 1}]

    real = FakeGraph()
    spy = make_graph_spy(real)

    assert spy.query("MATCH (n) RETURN n") == [{"n": 1}]
    assert spy.executed == ["MATCH (n) RETURN n"]
    # Non-query attributes delegate to the real graph untouched
    assert spy.structured_schema == {"relationships": []}
    # The spy passes GraphStore-style isinstance checks (same class chain)
    assert isinstance(spy, FakeGraph)
