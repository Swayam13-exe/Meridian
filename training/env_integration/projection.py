"""
training/env_integration/projection.py
========================================
Parses the model's raw text response into an (action_type, target) pair
the environment understands.

Split responsibility, on purpose:
  - THIS file only catches response-FORMAT problems: no <action> tag, or
    nothing after it that names a move. Clear near-misses are accepted (see
    the two rules below the strict pattern). What is left
    gets flagged invalid (valid=0) so verl-agent's bookkeeping knows the
    model failed to follow instructions, not just made a bad move.
  - Whether the *content* is a legal move (a real action_type, a sensible
    target) is the environment's job, not this file's. WorkforceEnv
    already handles an unrecognized action_type safely -- confirmed by
    testing it directly: no crash, a -0.3 penalty, and a clear error
    message. Duplicating that validation here would just be two places
    that can disagree about what's legal.

format_action() is the reverse of the parse: it writes a move in the exact
shape this file accepts. The prompt uses it to show the model its available
moves and its past moves in the same form it has to answer in. It lives
beside the parser so the two cannot drift apart; test_rendering.py checks
that whatever format_action writes, the parser reads back unchanged.
"""

from __future__ import annotations

import json
import re
from typing import List, Tuple

# The exact format the prompt asks for. It is always tried first, so whatever parsed before the
# near-miss rules below were added still parses to the same move.
_ACTION_TAG = re.compile(r"<action>\s*(\{.*?\})\s*</action>", re.DOTALL)
# Near-misses, measured on 868 responses of the untrained Qwen3-0.6B: the strict format accepted 39%,
# rule 1 raised that to 62% and rules 1 and 2 to 79%.
#   1. a complete JSON object straight after <action>, with the closing tag wrong or missing
_OPEN_BEFORE_OBJECT = re.compile(r"<action>\s*(?=\{)")
#   2. the two values written without braces: "request_document", "passport"
#      (also "approve_hr", "target": "")
_OPEN_BEFORE_PAIR = re.compile(r'<action>\s*"(\w+)"\s*,\s*(?:"target"\s*:\s*)?"([^"<>]*)"')


def meridian_projection(text_actions: List[str]) -> Tuple[List[Tuple[str, str]], List[int]]:
    actions: List[Tuple[str, str]] = []
    valids: List[int] = []
    for text in text_actions:
        action_type, target, is_valid = _parse_one(text)
        actions.append((action_type, target))
        valids.append(is_valid)
    return actions, valids


def format_action(action_type: str, target: str = "") -> str:
    """One move as the JSON object the model must write inside <action>...</action>:
    {"action_type": "...", "target": "..."}.

    json.dumps does the quoting, so a move whose text contains a quote or a newline
    (the model wrote it, so it can) still comes out on ONE line and cannot add lines
    to the prompt it is shown in."""
    return json.dumps({"action_type": action_type, "target": target})


def _parse_one(text: str) -> Tuple[str, str, int]:
    strict = _ACTION_TAG.search(text)
    if strict:
        try:
            move = _move_from(json.loads(strict.group(1)))
        except json.JSONDecodeError:
            move = None
        if move:
            return move[0], move[1], 1

    decoder = json.JSONDecoder()
    for opening in _OPEN_BEFORE_OBJECT.finditer(text):
        try:
            parsed, _ = decoder.raw_decode(text, opening.end())
        except json.JSONDecodeError:
            continue
        move = _move_from(parsed)
        if move:
            return move[0], move[1], 1

    pair = _OPEN_BEFORE_PAIR.search(text)
    if pair:
        return pair.group(1), pair.group(2), 1

    return "malformed_response", "", 0


def _move_from(parsed: dict) -> Tuple[str, str] | None:
    """(action_type, target) from a decoded object, or None if it does not name an action."""
    action_type = parsed.get("action_type")
    if not isinstance(action_type, str) or not action_type.strip():
        return None

    target = parsed.get("target", "")
    if not isinstance(target, str):
        target = str(target)

    return action_type.strip(), target