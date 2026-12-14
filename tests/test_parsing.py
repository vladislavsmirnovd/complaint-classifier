"""LLM answer parsing: anything that is not exactly one allowed label is INVALID."""
import pytest

from src.llm_classify import build_prompt, parse
from src.metrics import INVALID

LABELS = ["Fees or interest", "Closing your account", "Other"]


@pytest.mark.parametrize("raw,expected,status", [
    ('{"issue": "Fees or interest"}', "Fees or interest", "ok"),
    ('  {"issue":"Other"}\n', "Other", "ok"),
    ('{"issue": "fees or interest"}', INVALID, "not_a_label"),     # case matters
    ('{"issue": "Billing"}', INVALID, "not_a_label"),
    ('{"label": "Other"}', INVALID, "not_a_label"),
    ('Fees or interest', INVALID, "bad_json"),
    ('{"issue": "Other"', INVALID, "bad_json"),
    ('["Other"]', INVALID, "bad_json"),
    ('', INVALID, "empty"),
])
def test_parse(raw, expected, status):
    assert parse(raw, LABELS) == (expected, status)


def test_prompt_truncates_and_puts_complaint_last():
    tpl = "Defs:\n{label_definitions}\n{examples}\nComplaint: {complaint}"
    p = build_prompt(tpl, "a" * 5000, "- X: y", "", max_chars=2000)
    assert p.endswith("a" * 2000) and "a" * 2001 not in p
    assert p.index("- X: y") < p.index("aaaa")
