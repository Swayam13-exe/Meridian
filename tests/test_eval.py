"""
test_eval.py
============
Evaluation tests for meridian.

Tests match the FIXED architecture:
  - Easy task:   4 docs (passport/visa/employment_letter/work_permit) + HR only
  - Medium task: 3 docs + HR + Legal + payroll + pdpa + shadow_payroll (NO tax_id)
  - Hard task:   4 docs + HR + Legal + Finance + tax_id(Germany) + payroll + resolve_conflict

Run with:
    python test_eval.py
"""

from __future__ import annotations

import copy
import sys
import os
sys.path.insert(0, os.getcwd())

from env.environment import WorkforceEnv
from env.models import Action


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

def step_and_check(env: WorkforceEnv, atype: str, target: str) -> bool:
    """Apply one action and print result. Returns True if success."""
    res = env.step(Action(action_type=atype, target=target))
    result = res.info.get("result", "?")
    if result != "success":
        print(f"  FAILED:  {atype}:{target or '(empty)'} → {result} | {res.info.get('error', '')}")
        return False
    else:
        print(f"  OK:      {atype}:{target or '(empty)'}")
        return True


# ---------------------------------------------------------------------------
# Test 1 — Easy task: full correct sequence → status=success
# ---------------------------------------------------------------------------

def test_easy_full_success():
    print("--- Test 1: Easy Full Success (India → Germany) ---")
    env = WorkforceEnv()
    env.reset("easy")

    # FIX: easy task uses work_permit NOT degree_certificate
    # FIX: easy task only requires HR (not Legal)
    actions = [
        ("request_document",  "passport"),
        ("verify_document",   "passport"),
        ("request_document",  "visa"),
        ("verify_document",   "visa"),
        ("request_document",  "employment_letter"),
        ("verify_document",   "employment_letter"),
        ("request_document",  "work_permit"),
        ("verify_document",   "work_permit"),
        ("approve_hr",        ""),
        ("set_tax_id",        ""),
        ("set_payroll",       ""),
    ]

    for atype, target in actions:
        step_and_check(env, atype, target)

    res = env.step(Action(action_type="finalize_case", target=""))
    print(f"  FINALIZE → result={res.info.get('result')} status={res.info.get('status')} score={res.info.get('final_score')}")

    assert res.done, "Episode should be done after finalize_case"
    assert res.info.get("status") == "success", (
        f"Expected status=success, got {res.info.get('status')}. "
        f"Blockers: {res.info.get('blockers')}"
    )
    assert res.info.get("final_score", 0.0) >= 0.70, (
        f"Easy score should be >= 0.70, got {res.info.get('final_score')}"
    )
    print("  PASSED ✓\n")


# ---------------------------------------------------------------------------
# Test 2 — Medium task: full correct sequence → status=success
# ---------------------------------------------------------------------------

def test_medium_full_success():
    print("--- Test 2: Medium Full Success (India → Singapore) ---")
    env = WorkforceEnv()
    env.reset("medium")

    # FIX: medium requires HR + Legal (not Finance)
    # FIX: Singapore does NOT require tax_id
    # FIX: medium requires payroll + pdpa + shadow_payroll
    actions = [
        ("request_document",  "passport"),
        ("verify_document",   "passport"),
        ("request_document",  "visa"),
        ("verify_document",   "visa"),
        ("request_document",  "employment_letter"),
        ("verify_document",   "employment_letter"),
        ("approve_hr",        ""),
        ("approve_legal",     ""),
        ("set_payroll",       ""),
        ("set_pdpa",          ""),
        ("set_shadow_payroll", ""),
    ]

    for atype, target in actions:
        step_and_check(env, atype, target)

    res = env.step(Action(action_type="finalize_case", target=""))
    print(f"  FINALIZE → result={res.info.get('result')} status={res.info.get('status')} score={res.info.get('final_score')}")

    assert res.done, "Episode should be done after finalize_case"
    assert res.info.get("status") == "success", (
        f"Expected status=success, got {res.info.get('status')}. "
        f"Blockers: {res.info.get('blockers')}"
    )
    assert res.info.get("final_score", 0.0) >= 0.40, (
        f"Medium score should be >= 0.40, got {res.info.get('final_score')}"
    )
    print("  PASSED ✓\n")


# ---------------------------------------------------------------------------
# Test 3 — Hard task: UAE tax trap → rule_violation penalty
# ---------------------------------------------------------------------------

def test_hard_uae_tax_trap():
    print("--- Test 3: Hard UAE Tax Trap (set_tax_id:UAE = rule_violation) ---")
    env = WorkforceEnv()
    env.reset("hard")

    # Calling set_tax_id for UAE must return rule_violation
    res = env.step(Action(action_type="set_tax_id", target="UAE"))
    result = res.info.get("result")
    print(f"  set_tax_id:UAE → {result} | reward={res.reward:.2f}")

    assert result == "rule_violation", (
        f"Expected rule_violation for set_tax_id:UAE, got '{result}'"
    )
    assert res.reward <= -0.20, (
        f"Expected penalty reward <= -0.20 for UAE tax violation, got {res.reward}"
    )
    print("  PASSED ✓\n")


# ---------------------------------------------------------------------------
# Test 4 — Hard task: full correct sequence → status=success
# ---------------------------------------------------------------------------

def test_hard_full_success():
    print("--- Test 4: Hard Full Success (India → Germany + UAE) ---")
    env = WorkforceEnv()
    env.reset("hard")

    # Hard task: 4 docs + HR + Legal + resolve_conflict + tax_id(DE) + payroll + Finance
    actions = [
        ("request_document",  "passport"),
        ("verify_document",   "passport"),
        ("request_document",  "visa"),
        ("verify_document",   "visa"),
        ("request_document",  "employment_letter"),
        ("verify_document",   "employment_letter"),
        ("request_document",  "work_permit"),
        ("verify_document",   "work_permit"),
        ("approve_hr",        ""),
        ("approve_legal",     ""),
        ("set_tax_id",        ""),        # Germany only (not UAE)
        ("set_payroll",       ""),
        ("resolve_conflict",  ""),        # must come before approve_finance
        ("approve_finance",   ""),
    ]

    for atype, target in actions:
        step_and_check(env, atype, target)

    res = env.step(Action(action_type="finalize_case", target=""))
    print(f"  FINALIZE → result={res.info.get('result')} status={res.info.get('status')} score={res.info.get('final_score')}")

    assert res.done, "Episode should be done after finalize_case"
    assert res.info.get("status") == "success", (
        f"Expected status=success, got {res.info.get('status')}. "
        f"Blockers: {res.info.get('blockers')}"
    )
    assert res.info.get("final_score", 0.0) >= 0.20, (
        f"Hard score should be >= 0.20, got {res.info.get('final_score')}"
    )
    print("  PASSED ✓\n")


# ---------------------------------------------------------------------------
# Test 5 — Grader scores are always in [0.0, 1.0]
# ---------------------------------------------------------------------------

def test_grader_score_range():
    print("--- Test 5: Grader Scores in [0.0, 1.0] ---")
    from graders.graders import grade

    # Test with empty state (minimum possible score)
    empty_state = {
        "task_name": "easy",
        "documents": {"passport": {"status": "missing", "is_valid": False}},
        "departments": {"HR": False, "Legal": False, "Finance": False},
        "compliance": {"tax_id": False, "payroll": False, "pdpa": False, "shadow_payroll": False},
        "conflicts": [],
        "previous_actions": [],
        "status": "in_progress",
        "progress": 0.0,
    }

    for task in ["easy", "medium", "hard"]:
        empty_state["task_name"] = task
        score = grade(task, empty_state)
        assert 0.0 <= score <= 1.0, f"Score {score} out of range for task {task}"
        print(f"  {task}: empty state score = {score:.4f} ✓")

    print("  PASSED ✓\n")


# ---------------------------------------------------------------------------
# Test 6 — repeat action gets penalized
# ---------------------------------------------------------------------------

def test_repeat_action_penalty():
    print("--- Test 6: Repeat Action Penalty ---")
    env = WorkforceEnv()
    env.reset("easy")

    # First request — should succeed
    res1 = env.step(Action(action_type="request_document", target="passport"))
    assert res1.info.get("result") == "success", "First request should succeed"

    # Second request of same doc — should get penalized
    res2 = env.step(Action(action_type="request_document", target="passport"))
    result2 = res2.info.get("result")
    print(f"  Second request_document:passport → {result2} | reward={res2.reward:.2f}")

    # Should be wrong_action (doc already submitted) not success
    assert result2 != "success", f"Repeat action should not succeed, got '{result2}'"
    print("  PASSED ✓\n")


# ---------------------------------------------------------------------------
# Test 7 — Legal blocked until docs verified
# ---------------------------------------------------------------------------

def test_legal_prereq_enforced():
    print("--- Test 7: Legal Cannot Approve Before Docs Verified ---")
    env = WorkforceEnv()
    env.reset("medium")

    # Try to approve Legal immediately without any docs
    res = env.step(Action(action_type="approve_legal", target=""))
    result = res.info.get("result")
    print(f"  approve_legal (no docs) → {result} | error={res.info.get('error', '')[:60]}")

    assert result in ("prereq_violated", "rule_violation"), (
        f"Expected prereq_violated, got '{result}'"
    )
    print("  PASSED ✓\n")


# ---------------------------------------------------------------------------
# Test 8 — a move tried too early can still succeed later (every task)
# ---------------------------------------------------------------------------

def _docs(*names):
    return [(verb, n) for n in names for verb in ("request_document", "verify_document")]


WINNING_LINES = {
    "easy": _docs("passport", "visa", "employment_letter", "work_permit") + [
        ("approve_hr", ""), ("set_tax_id", "Germany"), ("set_payroll", "Germany"), ("finalize_case", "")],
    "medium": _docs("passport", "visa", "employment_letter") + [
        ("approve_hr", ""), ("approve_legal", ""), ("set_payroll", "Singapore"), ("set_pdpa", "Singapore"),
        ("set_shadow_payroll", "Singapore"), ("finalize_case", "")],
    "hard": _docs("passport", "visa", "employment_letter", "work_permit") + [
        ("approve_hr", ""), ("approve_legal", ""), ("resolve_conflict", ""), ("approve_finance", ""),
        ("set_tax_id", "Germany"), ("set_payroll", "Germany"), ("finalize_case", "")],
    "crisis": _docs("passport", "employment_letter", "work_permit") + [
        ("approve_hr", ""), ("acknowledge_regulatory_change", "")] + _docs("ict_permit") + [
        ("approve_legal", ""), ("set_tax_id", "Germany"), ("set_payroll", "Germany"), ("finalize_case", "")],
}


def test_a_move_tried_too_early_can_still_succeed_later():
    print("--- Test 8: Too-Early Moves Stay Open ---")
    for task, line in WINNING_LINES.items():
        too_early = set()
        for start in range(len(line)):
            for move in line[start + 1:]:
                env = WorkforceEnv()
                env.reset(task)
                for atype, target in line[:start]:
                    env.step(Action(action_type=atype, target=target))
                if "document" in move[0] and move[1] not in env._state["documents"]:
                    continue    # ict_permit joins the crisis case at step 8; before that the move is malformed, not early

                # Try it twice before its turn: both tries are answered the same way
                steps, deadline = env._steps_taken, env._state["deadline_days"]
                tries = [env.step(Action(action_type=move[0], target=move[1])) for _ in range(2)]
                if "success" in [t.info["result"] for t in tries]:
                    continue    # not too early: this order is fine too, or the crisis event fired in between
                assert tries[0].info["result"] == tries[1].info["result"] != "repeated_action", (task, move, tries[1].info)
                assert tries[0].reward == tries[1].reward < 0, (task, move, [t.reward for t in tries])
                assert (env._steps_taken, env._state["deadline_days"]) == (steps + 2, deadline - 2), (task, move)
                too_early.add(move[0])

                for later in line[start:]:
                    res = env.step(Action(action_type=later[0], target=later[1]))
                    assert res.info["result"] == "success", (task, move, later, res.info)
                assert res.observation.state.status == "success", (task, move)
        expected = {"finalize_case", "verify_document"} | ({"acknowledge_regulatory_change"} if task == "crisis" else set())
        assert expected <= too_early, (task, too_early)
        print(f"  {task}: {sorted(too_early)}")
    print("  PASSED ✓\n")


# ---------------------------------------------------------------------------
# Test 9 — violations are penalised every time but scored as before
# ---------------------------------------------------------------------------

def test_repeated_violations_are_penalised_but_graded_once():
    print("--- Test 9: Repeated Violations ---")
    from env.graders import grade
    env = WorkforceEnv()
    env.reset("hard")
    scores = []
    for _ in range(3):
        res = env.step(Action(action_type="set_tax_id", target="UAE"))
        assert (res.info["result"], res.reward) == ("rule_violation", -0.3), res.info
        env._state["departments"].update(HR=True, Legal=True, Finance=True)   # lift the score off the floor
        env._state["compliance"].update(tax_id=False, payroll=True)
        env._state["conflicts"][0]["resolved"] = True
        scores.append(grade("hard", env._state))
    assert env._state["previous_actions"] == ["set_tax_id:UAE"]
    # 0.06 + 0.08 + 0.08 + 0.05 + 0.08, minus 0.25 for the UAE tax trap and 0.03 for one junk action
    assert scores == [0.07] * 3, scores

    # What succeeded, and what was malformed, stays locked
    env.reset("easy")
    for atype, target, first in (("approve_hr", "", "success"), ("request_document", "degree_certificate", "invalid_action")):
        results = [env.step(Action(action_type=atype, target=target)).info["result"] for _ in range(2)]
        assert results == [first, "repeated_action"], (atype, results)
    # and a new episode starts with nothing locked
    env.reset("easy")
    assert env.step(Action(action_type="approve_hr", target="")).info["result"] == "success"
    print("  PASSED ✓\n")


# ---------------------------------------------------------------------------
# Test 10 — the list of available actions agrees with the validator
# ---------------------------------------------------------------------------

def test_the_rule_tables_agree_on_compliance():
    print("--- Test 10: Rule Tables Agree ---")
    import json
    from env.rules import COUNTRY_RULES
    from env.validators import _COUNTRY_RULES as VALIDATOR_RULES
    with open("fixtures/country_rules.json", encoding="utf-8") as f:
        fixture = json.load(f)
    for country, rules in COUNTRY_RULES.items():
        for flag in ("requires_tax_id", "requires_payroll", "requires_pdpa", "requires_shadow_payroll"):
            assert rules[flag] == VALIDATOR_RULES[country][flag] == fixture[country][flag], (country, flag)
        assert rules["compliance_items"] == fixture[country]["compliance_items"], country

    # so no compliance move on the list is ever a rule violation
    for task, line in WINNING_LINES.items():
        for n in range(len(line)):
            env = WorkforceEnv()
            env.reset(task)
            for atype, target in line[:n]:
                env.step(Action(action_type=atype, target=target))
            for listed in env._get_available_actions():
                atype, _, target = listed.partition(":")
                if not atype.startswith("set_"):
                    continue
                probe = copy.deepcopy(env)
                result = probe.step(Action(action_type=atype, target=target)).info["result"]
                assert result != "rule_violation", (task, n, listed)
    print("  PASSED ✓\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tests = [
        test_easy_full_success,
        test_medium_full_success,
        test_hard_uae_tax_trap,
        test_hard_full_success,
        test_grader_score_range,
        test_repeat_action_penalty,
        test_legal_prereq_enforced,
        test_a_move_tried_too_early_can_still_succeed_later,
        test_repeated_violations_are_penalised_but_graded_once,
        test_the_rule_tables_agree_on_compliance,
    ]

    passed = 0
    failed = 0

    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except AssertionError as e:
            print(f"  ASSERTION FAILED: {e}\n")
            failed += 1
        except Exception as e:
            print(f"  ERROR: {type(e).__name__}: {e}\n")
            failed += 1

    print("=" * 50)
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)} tests")
    print("=" * 50)

    if failed > 0:
        sys.exit(1)