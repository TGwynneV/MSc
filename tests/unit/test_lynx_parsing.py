from __future__ import annotations

import pytest

from daimonion.baselines.lynx import JudgeItem, build_prompt, parse_verdict

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("text", "verdict", "method"),
    [
        ('{"REASONING": ["ok"], "SCORE": "PASS"}', "PASS", "json"),
        ('```json\n{"REASONING": "x", "SCORE": "FAIL"}\n```', "FAIL", "json_fenced"),
        ('{"REASONING": - bullet with "quotes" broken, "SCORE": "FAIL"}', "FAIL", "regex"),
        ('"SCORE": pass', "PASS", "regex"),
        ("The answer is faithful.", "UNPARSEABLE", "none"),
        ('{"REASONING": "x", "SCORE": "MAYBE"}', "UNPARSEABLE", "none"),
    ],
)
def test_parse_verdict(text: str, verdict: str, method: str) -> None:
    assert parse_verdict(text) == (verdict, method)


def test_unparseable_is_never_pass() -> None:
    assert parse_verdict("")[0] == "UNPARSEABLE"


def test_prompt_contains_fields_verbatim() -> None:
    prompt = build_prompt(JudgeItem("e", "Q?", "Doc {with braces}", "Ans"))
    assert "QUESTION (THIS DOES NOT COUNT AS BACKGROUND INFORMATION):\nQ?\n" in prompt
    assert "DOCUMENT:\nDoc {with braces}\n" in prompt
    assert '{"REASONING": <your reasoning as bullet points>, "SCORE": <your final score>}' in prompt
