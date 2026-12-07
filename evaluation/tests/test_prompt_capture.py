"""Offline tests for the P2 classification prompt capture.

The captured _llm_classify_query prompt contains a literal JSON example
(single braces), so the harness must substitute the query with replace()
on a sentinel — never str.format(), which interprets the JSON braces as
replacement fields (the KeyError this test guards against).
"""

from lfl_eval import smoke_test


def test_captured_prompt_keeps_the_sentinel():
    prompt = smoke_test.capture_classification_prompt()

    assert smoke_test.SENTINEL in prompt
    # The JSON example with literal braces is present and untouched
    assert '"realtime"' in prompt


def test_substitution_replaces_only_the_sentinel():
    prompt = smoke_test.capture_classification_prompt()
    before_json_example = prompt[prompt.index('"realtime"'):prompt.index('"realtime"') + 60]

    substituted = prompt.replace(smoke_test.SENTINEL, "What is the HBW status?")

    assert smoke_test.SENTINEL not in substituted
    assert "What is the HBW status?" in substituted
    # The JSON example survived substitution byte-for-byte
    idx = substituted.index('"realtime"')
    assert substituted[idx:idx + 60] == before_json_example
