"""Offline tests for strip_reasoning (spec §6 C4).

Covers closed reasoning blocks, unclosed opening tags, and clean passthrough.
"""

from utils.llm_config import strip_reasoning

# Build the tags from parts so the literal tag text never depends on
# copy-paste of model-specific artifacts.
OPEN, CLOSE = "<think>", "</think>"


def test_closed_block_is_removed():
    text = OPEN + "internal deliberation" + CLOSE + 'Answer: {"realtime": true}'
    clean, leaked = strip_reasoning(text)
    assert clean == 'Answer: {"realtime": true}'
    assert leaked is True


def test_multiline_block_is_removed():
    text = OPEN + "line one\nline two\n" + CLOSE + "\nMATCH (n) RETURN n"
    clean, leaked = strip_reasoning(text)
    assert clean == "MATCH (n) RETURN n"
    assert leaked is True


def test_unclosed_tag_strips_everything_after_it():
    text = "MATCH (n) RETURN n" + OPEN + "trailing reasoning without close"
    clean, leaked = strip_reasoning(text)
    assert clean == "MATCH (n) RETURN n"
    assert leaked is True


def test_clean_text_passes_through():
    text = "MATCH (n:uc1:Component) RETURN n.name"
    clean, leaked = strip_reasoning(text)
    assert clean == text
    assert leaked is False


def test_empty_and_none_are_safe():
    assert strip_reasoning("") == ("", False)
    assert strip_reasoning(None) == (None, False)
