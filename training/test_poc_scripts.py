"""
training/test_poc_scripts.py
==============================
Checks on the 15-step proof-of-concept scripts and their checkpoint helpers.

  1. run_gigpo_poc15.sh differs from run_grpo_poc15.sh only in the lines about the algorithm.
  2. Both scripts keep every smoke-test setting except the ones deliberately changed, and the
     changed ones have the values the header comments give.
  3. The scripts really run: with a stand-in for verl (a fake python3 that records its arguments),
     a first launch asks for the validation before training, a second launch (a checkpoint exists)
     does not, unfinished and surplus checkpoints are cleared, environment overrides reach the
     trainer, and a failing trainer fails the script.
  4. prune_checkpoints keeps what it should.

Nothing here trains anything or needs a GPU.

Run with (from the repo root):
    python training/test_poc_scripts.py
"""

from __future__ import annotations

import os
import re
import stat
import subprocess
import sys
import tempfile

_repo_root = os.getcwd()
sys.path.insert(0, _repo_root)

T = os.path.join(_repo_root, "training")
GRPO = os.path.join(T, "run_grpo_poc15.sh")
GIGPO = os.path.join(T, "run_gigpo_poc15.sh")
SMOKE_GRPO = os.path.join(T, "run_grpo_smoke_test.sh")
SMOKE_GIGPO = os.path.join(T, "run_gigpo_smoke_test.sh")
UTILS = os.path.join(T, "ckpt_utils.sh")

# Lines that are really about the algorithm (and the folder names that follow from it).
ALGORITHM_LINES = ("algorithm.adv_estimator=", "algorithm.gamma=", "algorithm.gigpo.", "gigpo_mode=", "EXP=")

# Settings the proof of concept changes on purpose, relative to the smoke test.
CHANGED_FROM_SMOKE = {
    "data.train_batch_size", "data.val_batch_size", "env.seed", "env.max_steps", "env.rollout.n",
    "actor_rollout_ref.rollout.gpu_memory_utilization", "trainer.experiment_name",
    "trainer.save_freq", "trainer.test_freq", "trainer.val_before_train",
}
ADDED_TO_SMOKE = {
    "trainer.default_local_dir", "trainer.max_actor_ckpt_to_keep", "trainer.resume_mode", "trainer.total_training_steps",
    "env.meridian.action_menu",
}


def command_lines(path):
    lines = []
    with open(path, encoding="utf-8") as f:
        for raw in f.read().splitlines():
            line = raw.strip()
            if line and not line.startswith("#"):
                lines.append(line[:-1].rstrip() if line.endswith("\\") else line)
    return lines


def overrides(path):
    """key -> value for every Hydra override line in the script (the 'key=value' lines)."""
    found = {}
    for ln in command_lines(path):
        m = re.match(r"^\+?([A-Za-z_][\w.]*)=(.*)$", ln)
        if m and "." in m.group(1):
            key = ln.split("=", 1)[0].lstrip("+")
            assert key not in found, f"{os.path.basename(path)} sets {key} twice"
            found[key] = ln.split("=", 1)[1].rstrip(" \\")
    return found


def defaults(path):
    """NAME=${NAME:-default} lines at the top of the script -> {NAME: default}."""
    found = {}
    for ln in command_lines(path):
        m = re.match(r"^([A-Z_]+)=\$\{\1:-(.*)\}$", ln)
        if m:
            found[m.group(1)] = m.group(2)
    return found


def test_scripts_differ_only_in_the_algorithm_lines():
    grpo, gigpo = command_lines(GRPO), command_lines(GIGPO)
    split = lambda lines: ([ln for ln in lines if ln.startswith(ALGORITHM_LINES)],
                           [ln for ln in lines if not ln.startswith(ALGORITHM_LINES)])
    grpo_algo, grpo_rest = split(grpo)
    gigpo_algo, gigpo_rest = split(gigpo)
    assert grpo_rest == gigpo_rest, "a line outside the algorithm settings differs: " + \
        str([ln for ln in grpo_rest + gigpo_rest if (ln in grpo_rest) != (ln in gigpo_rest)])
    assert "algorithm.adv_estimator=grpo \\" not in grpo_rest
    o_grpo, o_gigpo = overrides(GRPO), overrides(GIGPO)
    assert o_grpo["algorithm.adv_estimator"] == "grpo" and o_gigpo["algorithm.adv_estimator"] == "gigpo"
    assert not any(k.startswith("algorithm.gigpo") for k in o_grpo)
    assert o_gigpo["algorithm.gamma"] == "0.95" and o_gigpo["algorithm.gigpo.step_advantage_w"] == "1.0"
    assert 'EXP="grpo_${RUN_TAG}"' in grpo_algo and 'EXP="gigpo_${RUN_TAG}"' in gigpo_algo
    assert len(grpo_rest) > 60, "suspiciously few settings were compared"


def test_gigpo_settings_match_the_smoke_test():
    smoke = overrides(SMOKE_GIGPO)
    poc = overrides(GIGPO)
    for key in ("algorithm.gamma", "algorithm.gigpo.step_advantage_w", "algorithm.adv_estimator"):
        assert poc[key] == smoke[key], key
    assert defaults(GIGPO)["RUN_TAG"] == "poc15"
    assert overrides(GIGPO)["algorithm.gigpo.mode"] == "$gigpo_mode"
    assert any(ln.startswith('gigpo_mode="mean_std_norm"') for ln in command_lines(GIGPO)), "gigpo_mode is not the smoke test's mean_std_norm"


def test_only_the_listed_settings_differ_from_the_smoke_test():
    for poc_path, smoke_path in ((GRPO, SMOKE_GRPO), (GIGPO, SMOKE_GIGPO)):
        poc, smoke = overrides(poc_path), overrides(smoke_path)
        name = os.path.basename(poc_path)
        removed = set(smoke) - set(poc)
        assert not removed, f"{name} dropped smoke-test settings: {sorted(removed)}"
        added = set(poc) - set(smoke)
        assert added == ADDED_TO_SMOKE, f"{name}: unexpected added settings {sorted(added ^ ADDED_TO_SMOKE)}"
        changed = {k for k in smoke if poc[k] != smoke[k]}
        assert changed == CHANGED_FROM_SMOKE, f"{name}: changed settings are {sorted(changed)}, expected {sorted(CHANGED_FROM_SMOKE)}"
        # the recipe the pre-flight measured, and the optimiser settings validated by the smoke run
        for key in ("actor_rollout_ref.actor.optim.lr", "actor_rollout_ref.model.lora_rank", "env.history_length",
                    "data.max_response_length", "data.max_prompt_length", "actor_rollout_ref.actor.ppo_mini_batch_size",
                    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu", "actor_rollout_ref.model.path"):
            assert poc[key] == smoke[key], f"{name}: {key}"
        assert poc["data.apply_chat_template_kwargs.enable_thinking"] == "False"
        assert poc["actor_rollout_ref.model.path"] == "Qwen/Qwen3-0.6B"


def test_default_values_are_the_proof_of_concept_values():
    for path in (GRPO, GIGPO):
        d = defaults(path)
        name = os.path.basename(path)
        assert d["TOTAL_STEPS"] == "15", name
        assert d["CASES_PER_STEP"] == "4", name       # one of each task
        assert d["GROUP_SIZE"] == "2", name
        assert d["MAX_EPISODE_STEPS"] == "20", name
        assert d["VAL_CASES"] == "4", name
        assert d["GPU_MEM_UTIL"] == "0.3", name
        assert d["ACTION_MENU"] == "filtered", name
        o = overrides(path)
        assert o["trainer.save_freq"] == "1" and o["trainer.resume_mode"] == "auto", name
        assert o["trainer.test_freq"] == "$TOTAL_STEPS", name        # validate only after the last step
        assert o["trainer.total_training_steps"] == "$TOTAL_STEPS", name
        assert o["trainer.max_actor_ckpt_to_keep"] == "2", name
        assert o["env.meridian.action_menu"] == "$ACTION_MENU", name


# ---------------------------------------------------------------- running the scripts with a fake trainer

FAKE_PYTHON = """#!/usr/bin/env bash
if [ "$1" = "-m" ] && [ "$2" = "verl.trainer.main_ppo" ]; then
    printf '%s\\n' "$@" > "$FAKE_ARGS_FILE"
    echo "fake verl ran"
    exit "${FAKE_EXIT:-0}"
fi
exec "$REAL_PYTHON" "$@"
"""


class Sandbox:
    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = self.tmp.name
        self.bin = os.path.join(root, "bin")
        os.makedirs(self.bin)
        fake = os.path.join(self.bin, "python3")
        with open(fake, "w") as f:
            f.write(FAKE_PYTHON)
        os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
        self.home = os.path.join(root, "home")
        os.makedirs(self.home)
        self.ckpt_root = os.path.join(root, "runs")
        self.args_file = os.path.join(root, "args.txt")

    def run(self, script, extra_env=None, extra_args=()):
        env = dict(os.environ)
        env.update({
            "PATH": self.bin + os.pathsep + env["PATH"], "HOME": self.home, "CKPT_ROOT": self.ckpt_root,
            "FAKE_ARGS_FILE": self.args_file, "REAL_PYTHON": sys.executable,
        })
        env.update(extra_env or {})
        for k in [k for k, v in env.items() if v is None]:
            del env[k]
        if os.path.exists(self.args_file):
            os.remove(self.args_file)
        proc = subprocess.run(["bash", script, *extra_args], cwd=_repo_root, env=env, capture_output=True, text=True)
        args = open(self.args_file).read().splitlines() if os.path.exists(self.args_file) else None
        return proc, args

    def run_dir(self, exp):
        return os.path.join(self.ckpt_root, exp)

    def make_checkpoints(self, exp, steps, tracker):
        d = os.path.join(self.run_dir(exp), "checkpoints")
        os.makedirs(d, exist_ok=True)
        for s in steps:
            os.makedirs(os.path.join(d, f"global_step_{s}", "actor"), exist_ok=True)
        with open(os.path.join(d, "latest_checkpointed_iteration.txt"), "w") as f:
            f.write(str(tracker))
        return d


def test_first_launch_asks_for_the_baseline_validation_and_sets_up_the_run():
    import pandas as pd
    for script, exp in ((GRPO, "grpo_poc15"), (GIGPO, "gigpo_poc15")):
        sb = Sandbox()
        proc, args = sb.run(script)
        assert proc.returncode == 0, proc.stderr[-800:]
        assert args is not None, "the trainer was never launched"
        assert "trainer.val_before_train=True" in args
        ckpt_dir = os.path.join(sb.run_dir(exp), "checkpoints")
        for want in ("data.train_batch_size=4", "data.val_batch_size=4", "env.rollout.n=2", "env.max_steps=20",
                     "env.seed=0", "trainer.total_training_steps=15", "trainer.test_freq=15", "trainer.save_freq=1",
                     "trainer.resume_mode=auto", f"trainer.experiment_name={exp}", f"trainer.default_local_dir={ckpt_dir}",
                     "actor_rollout_ref.rollout.gpu_memory_utilization=0.3", "+env.meridian.action_menu=filtered"):
            assert want in args, f"{os.path.basename(script)}: missing {want}"
        # one data row per case per step, so one pass over the data is exactly 15 steps
        data_dir = os.path.join(sb.home, "data", "meridian_poc15")
        assert len(pd.read_parquet(os.path.join(data_dir, "train.parquet"))) == 60
        assert len(pd.read_parquet(os.path.join(data_dir, "val.parquet"))) == 4
        log = open(os.path.join(sb.run_dir(exp), "train.log")).read()
        assert "starting from step 0 of 15" in log and "fake verl ran" in log
        sb.tmp.cleanup()


def test_a_second_launch_resumes_clears_leftovers_and_skips_the_baseline_validation():
    for script, exp in ((GRPO, "grpo_poc15"), (GIGPO, "gigpo_poc15")):
        sb = Sandbox()
        # steps 1-3 finished, 4 was cut off while it was being written (tracker still says 3)
        ckpt_dir = sb.make_checkpoints(exp, steps=[1, 2, 3, 4], tracker=3)
        proc, args = sb.run(script)
        assert proc.returncode == 0, proc.stderr[-800:]
        assert "trainer.val_before_train=False" in args
        left = sorted(d for d in os.listdir(ckpt_dir) if d.startswith("global_step_"))
        assert left == ["global_step_2", "global_step_3"], left
        log = open(os.path.join(sb.run_dir(exp), "train.log")).read()
        assert "resuming from step 3 of 15" in log
        sb.tmp.cleanup()


def test_a_tracker_that_points_nowhere_counts_as_a_fresh_start():
    sb = Sandbox()
    d = sb.make_checkpoints("grpo_poc15", steps=[], tracker=5)       # tracker names a folder that does not exist
    proc, args = sb.run(GRPO)
    assert proc.returncode == 0, proc.stderr[-800:]
    assert "trainer.val_before_train=True" in args
    sb.tmp.cleanup()


def test_environment_overrides_and_extra_arguments_reach_the_trainer():
    import pandas as pd
    sb = Sandbox()
    proc, args = sb.run(GRPO, {"TOTAL_STEPS": "2", "CASES_PER_STEP": "2", "GROUP_SIZE": "4", "MAX_EPISODE_STEPS": "5",
                               "SEED": "7", "RUN_TAG": "rehearsal", "GPU_MEM_UTIL": "0.35"},
                        extra_args=("algorithm.norm_adv_by_std_in_grpo=False",))
    assert proc.returncode == 0, proc.stderr[-800:]
    for want in ("trainer.total_training_steps=2", "trainer.test_freq=2", "data.train_batch_size=2", "env.rollout.n=4",
                 "env.max_steps=5", "env.seed=7", "trainer.experiment_name=grpo_rehearsal",
                 "actor_rollout_ref.rollout.gpu_memory_utilization=0.35", "algorithm.norm_adv_by_std_in_grpo=False"):
        assert want in args, f"missing {want}"
    assert len(pd.read_parquet(os.path.join(sb.home, "data", "meridian_rehearsal", "train.parquet"))) == 4
    assert os.path.isdir(os.path.join(sb.ckpt_root, "grpo_rehearsal"))
    sb.tmp.cleanup()


def test_action_menu_reaches_the_trainer_the_same_way_for_both_algorithms():
    for script in (GRPO, GIGPO):
        sb = Sandbox()
        proc, args = sb.run(script, {"ACTION_MENU": "full"})
        assert proc.returncode == 0, proc.stderr[-800:]
        assert [a for a in args if "action_menu" in a] == ["+env.meridian.action_menu=full"], os.path.basename(script)
        sb.tmp.cleanup()


def test_no_rollout_seed_is_passed_to_the_engine():
    # verl turns any rollout setting named like a vLLM sampling argument into a per-request argument, so a
    # rollout seed makes every request sample identically (all steps of the 3-step GiGPO check came out the same).
    for script in (GRPO, GIGPO):
        assert not any("rollout.seed" in k for k in overrides(script)), os.path.basename(script)
        sb = Sandbox()
        _, args = sb.run(script, {"SEED": "7"})
        assert not any("rollout.seed" in a for a in args), args
        sb.make_checkpoints("grpo_poc15" if script == GRPO else "gigpo_poc15", steps=[5, 6], tracker=6)
        _, args = sb.run(script, {"SEED": "7"})
        assert not any("rollout.seed" in a for a in args), args
        assert "env.seed=7" in args
        sb.tmp.cleanup()


def test_the_scripts_refuse_to_start_without_ckpt_root():
    for script in (GRPO, GIGPO):
        sb = Sandbox()
        proc, args = sb.run(script, {"CKPT_ROOT": None})
        assert proc.returncode != 0, "the script started without CKPT_ROOT"
        assert "CKPT_ROOT" in proc.stderr, proc.stderr[-400:]
        assert args is None, "the trainer was launched without CKPT_ROOT"
        assert not os.path.exists(os.path.join(sb.home, "meridian_runs")), "a default run folder was created"
        proc, args = sb.run(script, {"CKPT_ROOT": ""})
        assert proc.returncode != 0 and args is None, "an empty CKPT_ROOT must be refused too"
        sb.tmp.cleanup()


def test_a_failing_trainer_fails_the_script():
    sb = Sandbox()
    proc, _ = sb.run(GIGPO, {"FAKE_EXIT": "3"})
    assert proc.returncode == 3, f"exit code {proc.returncode}"
    sb.tmp.cleanup()


def test_runs_do_not_share_a_folder():
    sb = Sandbox()
    sb.run(GRPO)
    sb.run(GIGPO)
    assert sorted(os.listdir(sb.ckpt_root)) == ["gigpo_poc15", "grpo_poc15"]
    sb.tmp.cleanup()


# ---------------------------------------------------------------- the helper functions on their own

def bash(snippet):
    return subprocess.run(["bash", "-c", f'set -euo pipefail; source "{UTILS}"; {snippet}'],
                          capture_output=True, text=True)


def test_prune_keeps_the_two_newest_complete_checkpoints_and_drops_unfinished_ones():
    with tempfile.TemporaryDirectory() as d:
        for s in (1, 2, 3, 9, 10, 11, 12):
            os.makedirs(os.path.join(d, f"global_step_{s}"))
        open(os.path.join(d, "latest_checkpointed_iteration.txt"), "w").write("11")
        open(os.path.join(d, "notes.txt"), "w").write("keep me")
        p = bash(f'prune_checkpoints "{d}"')
        assert p.returncode == 0, p.stderr
        left = sorted(x for x in os.listdir(d) if x.startswith("global_step_"))
        assert left == ["global_step_10", "global_step_11"], left        # 12 was unfinished, 1-3 and 9 are older than the newest two
        assert os.path.exists(os.path.join(d, "notes.txt"))


def test_prune_sorts_by_number_not_by_text():
    with tempfile.TemporaryDirectory() as d:
        for s in (2, 9, 10):
            os.makedirs(os.path.join(d, f"global_step_{s}"))
        open(os.path.join(d, "latest_checkpointed_iteration.txt"), "w").write("10\n")
        assert bash(f'prune_checkpoints "{d}"').returncode == 0
        left = sorted(x for x in os.listdir(d) if x.startswith("global_step_"))
        assert left == ["global_step_10", "global_step_9"], left


def test_prune_without_a_tracker_deletes_nothing():
    with tempfile.TemporaryDirectory() as d:
        for s in (1, 2, 3):
            os.makedirs(os.path.join(d, f"global_step_{s}"))
        assert bash(f'prune_checkpoints "{d}"').returncode == 0
        assert len(os.listdir(d)) == 3


def test_prune_and_has_checkpoint_cope_with_missing_folders():
    with tempfile.TemporaryDirectory() as d:
        missing = os.path.join(d, "nope")
        assert bash(f'prune_checkpoints "{missing}"').returncode == 0
        assert bash(f'has_checkpoint "{missing}"').returncode == 1
        os.makedirs(os.path.join(d, "global_step_4"))
        open(os.path.join(d, "latest_checkpointed_iteration.txt"), "w").write("4")
        assert bash(f'has_checkpoint "{d}"').returncode == 0
        assert bash(f'latest_step "{d}"').stdout == "4"


if __name__ == "__main__":
    tests = [
        test_scripts_differ_only_in_the_algorithm_lines,
        test_gigpo_settings_match_the_smoke_test,
        test_only_the_listed_settings_differ_from_the_smoke_test,
        test_default_values_are_the_proof_of_concept_values,
        test_first_launch_asks_for_the_baseline_validation_and_sets_up_the_run,
        test_a_second_launch_resumes_clears_leftovers_and_skips_the_baseline_validation,
        test_a_tracker_that_points_nowhere_counts_as_a_fresh_start,
        test_environment_overrides_and_extra_arguments_reach_the_trainer,
        test_action_menu_reaches_the_trainer_the_same_way_for_both_algorithms,
        test_no_rollout_seed_is_passed_to_the_engine,
        test_the_scripts_refuse_to_start_without_ckpt_root,
        test_a_failing_trainer_fails_the_script,
        test_runs_do_not_share_a_folder,
        test_prune_keeps_the_two_newest_complete_checkpoints_and_drops_unfinished_ones,
        test_prune_sorts_by_number_not_by_text,
        test_prune_without_a_tracker_deletes_nothing,
        test_prune_and_has_checkpoint_cope_with_missing_folders,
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