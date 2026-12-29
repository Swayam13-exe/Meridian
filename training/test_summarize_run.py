"""
training/test_summarize_run.py
===============================
Checks on summarize_run.py, which turns the console logs of the 15-step runs into tables.

The first test feeds it a line copied from a real smoke-run log (trimmed), so the parser is
checked against what verl-agent really prints and not against a format assumed here.

Run with (from the repo root):
    python training/test_summarize_run.py
"""

from __future__ import annotations

import csv
import os
import sys
import tempfile

_repo_root = os.getcwd()
sys.path.insert(0, _repo_root)

from training import summarize_run as sr

# Trimmed from the GRPO smoke-run log; the "(TaskRunner pid=...)" prefix is what Ray adds.
REAL_LINE = (
    "(TaskRunner pid=34224) step:1 - global_seqlen/min:21636.000 - actor/entropy_loss:0.179 - "
    "episode/valid_action_ratio:0.500 - actor/kl_loss:0.002 - actor/grad_norm:3.824 - "
    "perf/max_memory_allocated_gb:12.080 - training/global_step:1.000 - critic/advantages/max:2.054 - "
    "critic/advantages/min:-2.016 - episode/reward/mean:-0.262 - episode/length/mean:8.000 - "
    "episode/success_rate:0.000 - timing_s/step:468.938 - perf/throughput:46.138"
)


def step_line(step, reward, valid=0.5, success=0.0, extra=""):
    return (f"(TaskRunner pid=1) step:{step} - episode/reward/mean:{reward} - episode/success_rate:{success} - "
            f"episode/valid_action_ratio:{valid} - episode/length/mean:15.0 - critic/advantages/min:-1.0 - "
            f"critic/advantages/max:1.0 - actor/kl_loss:0.001 - actor/grad_norm:2.0 - timing_s/step:1800.0 - "
            f"perf/max_memory_allocated_gb:12.5{extra}")


def write_log(directory, name, lines):
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write("some other output\n" + "\n".join(lines) + "\n")
    return path


def test_parses_a_real_log_line():
    with tempfile.TemporaryDirectory() as d:
        steps = sr.parse_log(write_log(d, "real.log", [REAL_LINE, "Training Progress:  7%|#"]))
    assert list(steps) == [1]
    m = steps[1]
    assert m["episode/reward/mean"] == -0.262 and m["critic/advantages/min"] == -2.016
    assert m["episode/valid_action_ratio"] == 0.5 and m["timing_s/step"] == 468.938
    assert sr.training_steps(steps) == [1]


def test_last_copy_of_a_repeated_step_wins():
    with tempfile.TemporaryDirectory() as d:
        steps = sr.parse_log(write_log(d, "a.log", [step_line(3, -1.0), step_line(4, -0.9), step_line(3, -0.5)]))
    assert steps[3]["episode/reward/mean"] == -0.5 and sorted(steps) == [3, 4]


def test_validation_metrics_come_from_step_zero_and_the_last_step():
    lines = ["(TaskRunner pid=1) step:0 - val/text/test_score:-1.2 - val/success_rate:0.0"]
    lines += [step_line(s, -1.0 + 0.05 * s) for s in range(1, 14)]
    lines += [step_line(14, -0.3, extra=" - val/text/test_score:-0.4 - val/success_rate:0.25")]
    with tempfile.TemporaryDirectory() as d:
        steps = sr.parse_log(write_log(d, "v.log", lines))
    assert sr.val_metrics(steps, 0) == {"val/text/test_score": -1.2, "val/success_rate": 0.0}
    assert sr.val_metrics(steps, sr.training_steps(steps)[-1])["val/text/test_score"] == -0.4
    assert sr.training_steps(steps) == list(range(1, 15)), "step 0 must not count as a training step"


def test_trend_needs_ten_steps_and_compares_first_and_last_five():
    with tempfile.TemporaryDirectory() as d:
        short = sr.parse_log(write_log(d, "s.log", [step_line(s, 0.0) for s in range(1, 10)]))
        full = sr.parse_log(write_log(d, "f.log", [step_line(s, float(s)) for s in range(1, 16)]))
    assert sr.trend(short, "episode/reward/mean") is None
    assert sr.trend(full, "episode/reward/mean") == (3.0, 13.0)       # mean(1..5) and mean(11..15)


def test_summary_and_files_for_two_runs():
    with tempfile.TemporaryDirectory() as d:
        g = write_log(d, "grpo.log", [step_line(s, -1.0 + 0.02 * s, valid=0.4 + 0.01 * s) for s in range(1, 16)])
        h = write_log(d, "gigpo.log", [step_line(s, -1.0 + 0.04 * s, valid=0.4 + 0.02 * s) for s in range(1, 16)])
        out = os.path.join(d, "out")
        assert sr.main(["--grpo", g, "--gigpo", h, "--out-dir", out]) == 0
        md = open(os.path.join(out, "poc15_summary.md"), encoding="utf-8").read()
        rows = list(csv.reader(open(os.path.join(out, "poc15_metrics.csv"), encoding="utf-8")))
    assert "### GRPO" in md and "### GiGPO" in md and "first 5" in md and "noise" in md
    assert len(rows) == 1 + 30 and rows[0][:3] == ["run", "step", "episode/reward/mean"]
    assert "step min" in md and "| 1 |" in md
    # 1800 s per step is shown in minutes
    assert "30.0" in md


def test_one_run_alone_and_a_log_without_steps():
    with tempfile.TemporaryDirectory() as d:
        g = write_log(d, "grpo.log", [step_line(s, -1.0) for s in range(1, 4)])
        assert sr.main(["--grpo", g, "--out-dir", os.path.join(d, "o")]) == 0
        empty = write_log(d, "empty.log", ["nothing useful here"])
        assert sr.main(["--gigpo", empty, "--out-dir", os.path.join(d, "o2")]) == 1


def test_replayed_steps_are_flagged():
    with tempfile.TemporaryDirectory() as d:
        def line(step, reward, valid, amin, amax):
            return (f"step:{step} - episode/reward/mean:{reward} - episode/valid_action_ratio:{valid} - "
                    f"critic/advantages/min:{amin} - critic/advantages/max:{amax} - actor/kl_loss:0.01\n")
        path = os.path.join(d, "train.log")
        with open(path, "w") as f:
            f.write(line(1, -1.64, 0.38, -1.24, 1.41) + line(2, -1.57, 0.40, -1.10, 1.10) +
                    line(3, -1.64, 0.38, -1.24, 1.41) + line(4, -1.50, 0.35, -1.26, 1.40))
        text = "\n".join(sr.run_table("GRPO", sr.parse_log(path)))
        assert "repeat an earlier step" in text and "[3]" in text, text
        assert sr.repeated_steps(sr.parse_log(path)) == [3]
        # distinct steps are not flagged
        with open(path, "w") as f:
            f.write(line(1, -1.64, 0.38, -1.24, 1.41) + line(2, -1.57, 0.40, -1.10, 1.10))
        assert sr.repeated_steps(sr.parse_log(path)) == []
        assert "repeat an earlier step" not in "\n".join(sr.run_table("GRPO", sr.parse_log(path)))


def test_missing_steps_are_reported():
    with tempfile.TemporaryDirectory() as d:
        steps = sr.parse_log(write_log(d, "m.log", [step_line(1, 0.0), step_line(2, 0.0), step_line(5, 0.0)]))
    table = "\n".join(sr.run_table("GRPO", steps))
    assert "[3, 4]" in table


if __name__ == "__main__":
    tests = [
        test_parses_a_real_log_line,
        test_last_copy_of_a_repeated_step_wins,
        test_validation_metrics_come_from_step_zero_and_the_last_step,
        test_trend_needs_ten_steps_and_compares_first_and_last_five,
        test_summary_and_files_for_two_runs,
        test_one_run_alone_and_a_log_without_steps,
        test_replayed_steps_are_flagged,
        test_missing_steps_are_reported,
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