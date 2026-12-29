"""
training/env_integration/test_projection.py
=============================================
Checks on the action parser: the exact format, the two near-miss rules, and what must stay rejected.
The near-miss examples are copied from responses of the untrained model.

Run with (from the repo root):
    python training/env_integration/test_projection.py
"""

from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.getcwd())

from training.env_integration.projection import format_action, meridian_projection


def parse(text):
    actions, valids = meridian_projection([text])
    return actions[0], valids[0]


OBJ = '{"action_type": "request_document", "target": "visa"}'
MOVE = (("request_document", "visa"), 1)
REJECTED = (("malformed_response", ""), 0)


def test_the_exact_format_parses():
    assert parse(f"<action>{OBJ}</action>") == MOVE
    assert parse(f"<think>\n\n</think>\n\n<action>{OBJ}</action>") == MOVE
    assert parse(f"<action>{format_action('approve_hr')}</action>") == (("approve_hr", ""), 1)


def test_a_wrong_or_missing_closing_tag_is_accepted():
    for tail in ("<action>", "></action>", ">", "", "< /action>", "</action", '<action_result> {"status": "ok"} </action_result>'):
        assert parse("<action>" + OBJ + tail) == MOVE, repr(tail)


def test_two_values_without_braces_are_accepted():
    assert parse('<action>"request_document", "visa"</action>') == MOVE
    assert parse('<action>"approve_hr", "target": ""</action>') == (("approve_hr", ""), 1)
    assert parse('<action>"set_tax_id", "Germany"<action>') == (("set_tax_id", "Germany"), 1)


def test_with_two_moves_written_the_first_readable_one_is_taken():
    text = '<action>{"action_type": "approve_hr", "target": ""}<action>\n<action>' + OBJ + "</action>"
    assert parse(text) == (("approve_hr", ""), 1)


def test_things_that_do_not_clearly_name_a_move_stay_rejected():
    for text in (
        "I would request the visa.",
        "<action></action>",
        "<action>request_document</action>",
        '<action>"request_document"</action>',
        '<action>"request_document:visa"</action>',
        '<action type="request_document" target="visa">',
        '<action>{"action_type": "request_document", "target": </action>',
        '<action>{"action_type": "x" "target": "y"}</action>',
        '<action>{"target": "visa"}</action>',
        '<action>{"action_type": "  ", "target": "visa"}</action>',
        '<action>[1, 2]</action>',
        '<action>"set_tax_id", "Germany</action>',
        "<Action>" + OBJ + "</Action>",
        'The action is "request_document", "visa".',
    ):
        assert parse(text) == REJECTED, repr(text)


def test_everything_the_old_strict_parser_accepted_is_read_the_same_way():
    old = re.compile(r"<action>\s*(\{.*?\})\s*</action>", re.DOTALL)
    samples = [
        f"<action>{OBJ}</action>",
        f"<action>\n  {OBJ}\n</action> and more text",
        '<action>{"action_type": " approve_hr "}</action>',
        '<action>{"action_type": "set_tax_id", "target": 5}</action>',
        '<action>{"action_type": "a", "target": "</action>"}</action>',
        f"<action>{OBJ}</action><action>{format_action('approve_hr')}</action>",
    ]
    for text in samples:
        m = old.search(text)
        try:
            d = json.loads(m.group(1))
        except (AttributeError, json.JSONDecodeError):
            continue
        t = d.get("target", "")
        assert parse(text) == ((d["action_type"].strip(), t if isinstance(t, str) else str(t)), 1), repr(text)


if __name__ == "__main__":
    tests = [
        test_the_exact_format_parses,
        test_a_wrong_or_missing_closing_tag_is_accepted,
        test_two_values_without_braces_are_accepted,
        test_with_two_moves_written_the_first_readable_one_is_taken,
        test_things_that_do_not_clearly_name_a_move_stay_rejected,
        test_everything_the_old_strict_parser_accepted_is_read_the_same_way,
    ]

    passed = failed = 0
    for test_fn in tests:
        try:
            test_fn()
            print(f"  OK:  {test_fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  FAILED: {test_fn.__name__} -- {e}")
            failed += 1
        except Exception as e:
            print(f"  ERROR: {test_fn.__name__} -- {type(e).__name__}: {e}")
            failed += 1

    print("=" * 50)
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)} tests")
    print("=" * 50)

    if failed > 0:
        sys.exit(1)