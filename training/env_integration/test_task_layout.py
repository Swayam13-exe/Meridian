"""
training/env_integration/test_task_layout.py
==============================================
Checks that the members of one GRPO/GiGPO group are given the same task.

verl-agent forms a group from CONSECUTIVE environments: with group size n, environments
0..n-1 share one uid, n..2n-1 the next, and so on (rollout_loop.py: `if i % n == 0: new uid`).
The advantage of a trajectory is computed against the other members of its group, so a group
that mixes tasks compares an easy episode with a crisis episode and measures how hard the task
is, not how good the policy is.

The manager used to start each environment on task_pool[env_index % len(task_pool)]. With group
size 2 that put an easy and a medium episode in one group (and a hard and a crisis in the next);
with group size 4 every group held all four tasks. These tests pin the fix: the layout that
build_meridian_envs produces is the one the manager uses.

Run with (from the repo root):
    python training/env_integration/test_task_layout.py
"""

from __future__ import annotations

import ast
import os
import sys

_repo_root = os.getcwd()
sys.path.insert(0, _repo_root)

from training.env_integration.envs import build_meridian_envs
from training.env_integration.manager import MeridianEnvironmentManager

POOL = ["easy", "medium", "hard", "crisis"]
PATCH_FILE = os.path.join(_repo_root, "training", "patch_env_registry.py")


def tasks_after_reset(env_num, group_n, seed=0, is_train=True):
    """The task each environment is really running after reset(), read from the environment's own state."""
    envs, task_names = build_meridian_envs(seed, env_num, group_n, POOL, is_train=is_train)
    manager = MeridianEnvironmentManager(envs, None, None, task_pool=POOL, task_names=task_names)
    obs, infos = manager.reset()
    started = [info["raw_observation"]["state"]["task_id"] if "task_id" in info["raw_observation"]["state"]
               else info["raw_observation"]["state"]["task_name"] for info in infos]
    return started, task_names, obs


def blocks(items, n):
    return [items[i:i + n] for i in range(0, len(items), n)]


def test_every_group_runs_a_single_task():
    for env_num, group_n in [(2, 2), (4, 2), (2, 4), (4, 4), (4, 1), (8, 2)]:
        started, _, _ = tasks_after_reset(env_num, group_n)
        for g, block in enumerate(blocks(started, group_n)):
            assert len(set(block)) == 1, f"batch={env_num} group={group_n}: group {g} mixes tasks {block}"


def test_a_batch_of_four_covers_all_four_tasks_once():
    for group_n in (1, 2, 4):
        started, _, _ = tasks_after_reset(4, group_n)
        per_group = [b[0] for b in blocks(started, group_n)]
        assert sorted(per_group) == sorted(POOL), f"group size {group_n}: groups ran {per_group}"


def test_environments_start_on_the_task_the_layout_names():
    for env_num, group_n in [(4, 2), (2, 4)]:
        started, task_names, _ = tasks_after_reset(env_num, group_n)
        assert started == task_names


def test_group_members_see_the_same_first_prompt():
    # Same task, same start: the trajectories in a group differ only through what the model samples.
    _, _, obs = tasks_after_reset(4, 2)
    prompts = obs["text"]
    for g, block in enumerate(blocks(prompts, 2)):
        assert block[0] == block[1], f"group {g} starts from two different prompts"


def test_validation_layout_is_one_of_each_task_in_pool_order():
    started, _, _ = tasks_after_reset(4, 1, seed=1000, is_train=False)
    assert started == POOL


def test_without_task_names_the_old_index_cycle_is_unchanged():
    # Callers that do not pass task_names (older tests, other scripts) keep the previous behaviour.
    envs, _ = build_meridian_envs(0, 2, 2, POOL)
    manager = MeridianEnvironmentManager(envs, None, None, task_pool=POOL)
    _, infos = manager.reset()
    state = infos[0]["raw_observation"]["state"]
    key = "task_id" if "task_id" in state else "task_name"
    assert [i["raw_observation"]["state"][key] for i in infos] == POOL


def test_task_names_of_the_wrong_length_are_rejected():
    envs, names = build_meridian_envs(0, 2, 2, POOL)
    try:
        MeridianEnvironmentManager(envs, None, None, task_pool=POOL, task_names=names[:-1])
    except ValueError as e:
        assert "task_names" in str(e)
    else:
        raise AssertionError("a task_names list shorter than the number of environments was accepted")


def test_task_names_passed_to_reset_still_win():
    envs, names = build_meridian_envs(0, 4, 1, POOL)
    manager = MeridianEnvironmentManager(envs, None, None, task_pool=POOL, task_names=names)
    wanted = ["crisis", "crisis", "easy", "easy"]
    _, infos = manager.reset(kwargs={"task_names": wanted})
    state = infos[0]["raw_observation"]["state"]
    key = "task_id" if "task_id" in state else "task_name"
    assert [i["raw_observation"]["state"][key] for i in infos] == wanted


def test_the_registry_patch_hands_the_layout_to_both_managers():
    # patch_env_registry imports verl-agent, which is not installed everywhere these tests run,
    # so read the source instead of importing it.
    with open(PATCH_FILE, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "id", "") == "MeridianEnvironmentManager"]
    assert len(calls) == 2, "expected one training and one validation manager"
    for call in calls:
        assert "task_names" in [kw.arg for kw in call.keywords], "a manager is built without the task layout"


if __name__ == "__main__":
    tests = [
        test_every_group_runs_a_single_task,
        test_a_batch_of_four_covers_all_four_tasks_once,
        test_environments_start_on_the_task_the_layout_names,
        test_group_members_see_the_same_first_prompt,
        test_validation_layout_is_one_of_each_task_in_pool_order,
        test_without_task_names_the_old_index_cycle_is_unchanged,
        test_task_names_of_the_wrong_length_are_rejected,
        test_task_names_passed_to_reset_still_win,
        test_the_registry_patch_hands_the_layout_to_both_managers,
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