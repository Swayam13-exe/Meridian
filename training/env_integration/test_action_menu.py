"""
training/env_integration/test_action_menu.py
==============================================
Checks on the action_menu setting: which actions the prompt lists.

  1. "filtered" (the default) is byte-identical to the prompts from before the setting existed.
  2. "full" lists every action of the case, compared with lists written out by hand here and with the
     environment's handler table, before and after the crisis event, and never consults the filtered list.
  3. The order of the full menu is stable within an episode, identical for the members of a GRPO/GiGPO
     group, different between groups and episodes, reproducible in another process, and favours no action.
  4. The prompt says that the full list is not a list of valid moves, and still parses as before.

No GPU, Ray or verl-agent needed.

Run with (from the repo root):
    python training/env_integration/test_action_menu.py
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
import types

_repo_root = os.getcwd()
sys.path.insert(0, _repo_root)

from env.environment import VALID_ACTION_TYPES, WorkforceEnv
from env.models import Action
from training.env_integration.envs import FULL_MENU_NOTE, build_meridian_envs
from training.env_integration.manager import MeridianEnvironmentManager
from training.env_integration.projection import format_action, meridian_projection

TASKS = ["easy", "medium", "hard", "crisis"]
ACTIONS_PREFIX = "Available actions: "

# SHA-256 of the 1728 prompts of filtered_prompts() below, computed with the code from before action_menu
# existed, plus one later fix: the medium task no longer lists set_tax_id:Singapore. The moves played there
# contain no rule violations: how a repeated one is answered was changed later, too.
# If you change the prompt wording ON PURPOSE, recompute it; otherwise a mismatch is a bug.
FILTERED_PROMPTS_SHA256 = "b5d1decb4b2623eb87d2b2f1b222c95f339b841e6531e51b185c313523a9373c"

NOISE = ["no action here", '<action>{"action_type": "dance", "target": ""}</action>',
         '<action>{"action_type": "approve_legal", "target": ""}</action>',
         '<action>{"action_type": "request_document", "target": "visa"}</action>',
         '<action>{"action_type": "verify_document", "target": "visa"}</action>']

NO_TARGET = {"approve_hr", "approve_legal", "approve_finance", "resolve_conflict",
             "acknowledge_regulatory_change", "finalize_case"}


def documents(*names):
    return {f"{verb}_document:{n}" for verb in ("request", "verify") for n in names}


def compliance(*countries):
    return {f"{a}:{c}" for a in ("set_payroll", "set_tax_id", "set_shadow_payroll", "set_pdpa") for c in countries}


EXPECTED_MENU = {
    "easy": documents("passport", "visa", "employment_letter", "work_permit") | compliance("Germany") | NO_TARGET,
    "medium": documents("passport", "visa", "employment_letter") | compliance("Singapore") | NO_TARGET,
    "hard": documents("passport", "visa", "employment_letter", "work_permit") | compliance("Germany", "UAE") | NO_TARGET,
    "crisis": documents("passport", "visa", "employment_letter", "work_permit") | compliance("Germany") | NO_TARGET,
}
AFTER_CRISIS_EVENT = EXPECTED_MENU["crisis"] | documents("ict_permit")


def reply(shorthand):
    action_type, _, target = shorthand.partition(":")
    return f"<action>{format_action(action_type, target)}</action>"


def make_manager(env_num=4, group_n=2, seed=0, **build_kwargs):
    envs, names = build_meridian_envs(seed=seed, env_num=env_num, group_n=group_n, task_pool=TASKS,
                                      is_train=False, **build_kwargs)
    config = types.SimpleNamespace(env=types.SimpleNamespace(history_length=5))
    return MeridianEnvironmentManager(envs, meridian_projection, config, task_pool=TASKS, task_names=names)


def menus(infos):
    return [info["raw_observation"]["available_actions"] for info in infos]


def first_menus(resets=1, **kwargs):
    """The full menu of every environment after each of `resets` resets."""
    manager = make_manager(action_menu="full", **kwargs)
    return [menus(manager.reset()[1]) for _ in range(resets)]


def episode(task, env, n_moves=34):
    """Random listed moves; yields the environment's observation at every step."""
    rng = random.Random(task)
    obs = env.reset(task)
    yield obs
    for _ in range(n_moves):
        # finalize_case is left out so that the episode lasts long enough
        action_type, _, target = rng.choice([a for a in obs.available_actions if a != "finalize_case"]).partition(":")
        obs = env.step(Action(action_type=action_type, target=target)).observation
        yield obs


# ---------------------------------------------------------------------------
# 1. filtered mode
# ---------------------------------------------------------------------------

def filtered_prompts(**build_kwargs):
    texts = []
    for seed in range(6):
        rng = random.Random(seed)
        manager = make_manager(seed=seed, **build_kwargs)
        obs, infos = manager.reset()
        texts += obs["text"]
        for _ in range(35):
            replies = []
            for moves in menus(infos):
                noisy = not moves or rng.random() < 0.15
                replies.append(rng.choice(NOISE) if noisy else reply(rng.choice(moves)))
            obs, _, _, infos = manager.step(replies)
            texts += obs["text"]
    return texts


def test_filtered_prompts_are_byte_identical_to_the_ones_before_the_setting():
    for kwargs in ({}, {"action_menu": "filtered"}):
        texts = filtered_prompts(**kwargs)
        assert len(texts) == 1728
        assert hashlib.sha256("\x00".join(texts).encode()).hexdigest() == FILTERED_PROMPTS_SHA256, kwargs


def test_unknown_menu_names_are_rejected():
    for bad in ("Full", "", "all", None):
        try:
            build_meridian_envs(seed=0, env_num=1, group_n=1, task_pool=TASKS, action_menu=bad)
        except ValueError as e:
            assert "action_menu" in str(e)
        else:
            raise AssertionError(f"action_menu={bad!r} was accepted")


# ---------------------------------------------------------------------------
# 2. full mode lists everything
# ---------------------------------------------------------------------------

def test_the_full_menu_is_complete_at_every_step():
    for task in TASKS:
        n_after_event = 0
        for obs in episode(task, WorkforceEnv(action_menu="full")):
            fired = obs.state.regulatory_event_fired
            n_after_event += fired
            expected = AFTER_CRISIS_EVENT if fired else EXPECTED_MENU[task]
            assert len(obs.available_actions) == len(set(obs.available_actions)), "an action is listed twice"
            assert set(obs.available_actions) == expected, (task, set(obs.available_actions) ^ expected)
        assert (n_after_event > 10) == (task == "crisis"), (task, n_after_event)


def test_the_full_menu_covers_the_handler_table():
    env = WorkforceEnv(action_menu="full")
    menu = env.reset("hard").available_actions
    assert {a.partition(":")[0] for a in menu} == VALID_ACTION_TYPES
    for action_type in VALID_ACTION_TYPES:
        env.reset("hard")
        _, error, _ = env._dispatch(Action(action_type=action_type, target="passport" if "document" in action_type else ""))
        assert "No handler" not in (error or ""), action_type


def test_the_full_menu_contains_the_filtered_one_but_is_not_built_from_it():
    class NoFilter(WorkforceEnv):
        def _get_available_actions(self):
            raise AssertionError("the full menu consulted the filtered list")

    for task in TASKS:
        assert set(NoFilter(action_menu="full").reset(task).available_actions) == EXPECTED_MENU[task]
        env = WorkforceEnv(action_menu="full")
        for obs in episode(task, env):
            assert set(env._get_available_actions()) <= set(obs.available_actions), task


# ---------------------------------------------------------------------------
# 3. order
# ---------------------------------------------------------------------------

def test_the_order_never_changes_within_an_episode():
    for task in TASKS:
        observed = [obs.available_actions for obs in episode(task, WorkforceEnv(action_menu="full"))]
        for menu in observed:
            # ict_permit joins the crisis case at step 8; the actions that were there before keep their order
            assert [a for a in menu if a in EXPECTED_MENU[task]] == observed[0], task
        assert all(menu == observed[-1] for menu in observed[10:]), task


def test_replicas_of_a_group_share_one_order_and_groups_and_episodes_do_not():
    for group_n in (2, 8):
        # one task everywhere, so that groups can only differ in the order
        envs, names = build_meridian_envs(seed=0, env_num=4, group_n=group_n, task_pool=["hard"], action_menu="full")
        orders = []
        for _ in range(3):
            first = menus(envs.reset(names)[1])
            # the members now go different ways; the order must stay shared
            _, _, _, infos = envs.step([(a, t) for a, _, t in (m[i % len(m)].partition(":") for i, m in enumerate(first))])
            assert menus(infos) == first
            for g in range(4):
                block = first[g * group_n:(g + 1) * group_n]
                assert all(m == block[0] for m in block), f"group {g} mixes orders"
                orders.append(tuple(block[0]))
        assert len(set(orders)) == 12, "two groups or two episodes were given the same order"


def test_the_order_depends_only_on_the_seed():
    here = first_menus(resets=2, seed=3)
    assert here == first_menus(resets=2, seed=3)
    assert here != first_menus(resets=2, seed=4)
    # another process, with another hash seed: what a Ray worker or the other algorithm's run would see
    code = ("import json, sys; sys.path[:0] = ['.', 'training/env_integration']; import test_action_menu as t; "
            "print(json.dumps(t.first_menus(resets=2, seed=3)))")
    done = subprocess.run([sys.executable, "-c", code], cwd=_repo_root, capture_output=True, text=True,
                          env={**os.environ, "PYTHONHASHSEED": "12345"})
    assert done.returncode == 0, done.stderr[-500:]
    assert json.loads(done.stdout) == here


def test_no_action_has_a_favourite_position():
    env, n = WorkforceEnv(action_menu="full"), 2000
    total = dict.fromkeys(EXPECTED_MENU["hard"], 0)
    for seed in range(n):
        for position, action in enumerate(env.reset("hard", menu_seed=str(seed)).available_actions):
            total[action] += position
    middle = (len(total) - 1) / 2
    for action, s in total.items():
        assert abs(s / n - middle) < 0.75, (action, s / n, middle)     # the standard error is about 0.14


# ---------------------------------------------------------------------------
# 4. what the prompt says
# ---------------------------------------------------------------------------

def test_the_full_prompt_explains_the_list_and_still_parses():
    manager = make_manager(action_menu="full")
    obs, infos = manager.reset()
    for step in range(10):
        for prompt, menu in zip(obs["text"], menus(infos)):
            lines = prompt.rstrip().split("\n")
            assert sum(ln.startswith(ACTIONS_PREFIX) for ln in lines) == 1
            assert lines[-3].startswith(ACTIONS_PREFIX) and lines[-4] == FULL_MENU_NOTE and lines[-2] == ""
            assert lines[-3] == ACTIONS_PREFIX + ", ".join(
                format_action(*a.partition(":")[::2]) for a in menu)
            for action in menu:
                action_type, _, target = action.partition(":")
                assert meridian_projection([reply(action)]) == ([(action_type, target)], [1])
        # the history quotes the first line of an observation: it must stay the result, not the note
        assert step == 0 or all("Result: Last action" in p and f"Result: {FULL_MENU_NOTE}" not in p for p in obs["text"])
        obs, _, _, infos = manager.step([reply(m[step]) for m in menus(infos)])


if __name__ == "__main__":
    tests = [
        test_filtered_prompts_are_byte_identical_to_the_ones_before_the_setting,
        test_unknown_menu_names_are_rejected,
        test_the_full_menu_is_complete_at_every_step,
        test_the_full_menu_covers_the_handler_table,
        test_the_full_menu_contains_the_filtered_one_but_is_not_built_from_it,
        test_the_order_never_changes_within_an_episode,
        test_replicas_of_a_group_share_one_order_and_groups_and_episodes_do_not,
        test_the_order_depends_only_on_the_seed,
        test_no_action_has_a_favourite_position,
        test_the_full_prompt_explains_the_list_and_still_parses,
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
