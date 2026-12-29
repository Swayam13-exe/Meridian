"""
training/summarize_run.py
==========================
Turns the training logs of the 15-step proof of concept into one table per run, a GRPO-vs-GiGPO
comparison, a CSV, and (if matplotlib is installed) a picture of the curves.

verl-agent's console logger prints one line per training step,
    (TaskRunner pid=123) step:7 - episode/reward/mean:-0.41 - episode/success_rate:0.0 - ...
and the validation before step 1 and after the last step as extra metrics ("val/..." keys) on the
step:0 and the last step lines. If a session ended and the run was resumed, the same step can appear
twice in the log (cut off after it was logged but before it was saved), so the LAST copy of a step wins.

Usage (from the repo root):
    python training/summarize_run.py --grpo <path>/grpo_poc15/train.log --gigpo <path>/gigpo_poc15/train.log
    python training/summarize_run.py --grpo <path>/grpo_poc15/train.log          # one run on its own
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from typing import Dict, List, Optional

STEP_RE = re.compile(r"\bstep:(\d+) - (.+)$")

# (column title, metric key, number format). The order is the order of the table columns.
COLUMNS = [
    ("reward", "episode/reward/mean", "{:.2f}"),
    ("success", "episode/success_rate", "{:.2f}"),
    ("valid moves", "episode/valid_action_ratio", "{:.2f}"),
    ("episode len", "episode/length/mean", "{:.1f}"),
    ("adv min", "critic/advantages/min", "{:.2f}"),
    ("adv max", "critic/advantages/max", "{:.2f}"),
    ("kl", "actor/kl_loss", "{:.4f}"),
    ("grad norm", "actor/grad_norm", "{:.2f}"),
    ("step min", "timing_s/step", "{:.1f}"),
    ("GPU GB", "perf/max_memory_allocated_gb", "{:.1f}"),
]
# Training-curve metrics that get a first-5-versus-last-5 comparison.
TREND_KEYS = ["episode/reward/mean", "episode/success_rate", "episode/valid_action_ratio", "episode/length/mean"]


def parse_log(path: str) -> Dict[int, Dict[str, float]]:
    """step number -> {metric: value}. Step 0 holds the validation before training."""
    steps: Dict[int, Dict[str, float]] = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = STEP_RE.search(line.strip())
            if not m:
                continue
            metrics: Dict[str, float] = {}
            for token in m.group(2).split(" - "):
                key, sep, value = token.rpartition(":")
                if not sep:
                    continue
                try:
                    metrics[key.strip()] = float(value)
                except ValueError:
                    pass
            if metrics:
                steps[int(m.group(1))] = metrics      # a repeated step replaces the earlier copy
    return steps


def training_steps(steps: Dict[int, Dict[str, float]]) -> List[int]:
    return sorted(s for s, m in steps.items() if s >= 1 and "episode/reward/mean" in m)


def val_metrics(steps: Dict[int, Dict[str, float]], step: Optional[int]) -> Dict[str, float]:
    return {k: v for k, v in steps.get(step, {}).items() if k.startswith("val/")} if step is not None else {}


def _fmt(value, fmt):
    return "-" if value is None else fmt.format(value)


def _column_value(metrics, key):
    v = metrics.get(key)
    if v is not None and key == "timing_s/step":
        v = v / 60.0
    return v


def run_table(name: str, steps: Dict[int, Dict[str, float]]) -> List[str]:
    rows = training_steps(steps)
    head = ["step"] + [c[0] for c in COLUMNS]
    lines = [f"### {name}", "", "| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    for s in rows:
        cells = [str(s)] + [_fmt(_column_value(steps[s], key), fmt) for _, key, fmt in COLUMNS]
        lines.append("| " + " | ".join(cells) + " |")
    missing = [s for s in range(1, (rows[-1] if rows else 0) + 1) if s not in rows]
    if missing:
        lines += ["", f"Steps with no log line (the run was cut off before they printed): {missing}"]
    repeats = repeated_steps(steps)
    if repeats:
        lines += ["", f"Steps that repeat an earlier step's rollout numbers exactly (same reward, valid moves and advantage range): {repeats}. "
                      "These are probably the same samples drawn again, so count them as one, and do not read them as learning."]
    return lines


REPEAT_KEYS = ["episode/reward/mean", "episode/valid_action_ratio", "critic/advantages/min", "critic/advantages/max"]


def repeated_steps(steps: Dict[int, Dict[str, float]]) -> List[int]:
    """Steps whose reward, valid-move ratio and advantage range all equal an earlier step's, to the
    precision of the log. Fresh samples do not do that; a replayed draw does (see the GRPO run, where
    the first step after every resume repeated the first step of the previous session)."""
    seen = set()
    repeats = []
    for s in training_steps(steps):
        vals = tuple(steps[s].get(k) for k in REPEAT_KEYS)
        if None in vals:
            continue
        key = tuple(round(v, 3) for v in vals)
        if key in seen:
            repeats.append(s)
        seen.add(key)
    return repeats


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def trend(steps: Dict[int, Dict[str, float]], key: str, window: int = 5):
    """(mean of the first window steps, mean of the last window steps), or None if fewer than 2*window steps."""
    rows = training_steps(steps)
    if len(rows) < 2 * window:
        return None
    first = mean([steps[s].get(key) for s in rows[:window]])
    last = mean([steps[s].get(key) for s in rows[-window:]])
    return None if first is None or last is None else (first, last)


def summary_lines(runs: Dict[str, Dict[int, Dict[str, float]]]) -> List[str]:
    lines = ["## What changed over the run", "",
             "Mean of the first five training steps versus the last five (training episodes, sampled at temperature 1.0).", "",
             "| run | metric | first 5 | last 5 | change |", "|---|---|---|---|---|"]
    for name, steps in runs.items():
        for key in TREND_KEYS:
            t = trend(steps, key)
            if t:
                lines.append(f"| {name} | {key} | {t[0]:.3f} | {t[1]:.3f} | {t[1] - t[0]:+.3f} |")
    if not any(trend(steps, key) for steps in runs.values() for key in TREND_KEYS):
        lines.append("| (needs at least 10 training steps) | | | | |")
    lines += ["", "## Validation (4 episodes, one per task, temperature 0.4)", ""]
    last_step = {name: (training_steps(s)[-1] if training_steps(s) else None) for name, s in runs.items()}
    any_val = False
    for name, steps in runs.items():
        before, after = val_metrics(steps, 0), val_metrics(steps, last_step[name])
        for key in sorted(set(before) | set(after)):
            any_val = True
            b, a = before.get(key), after.get(key)
            delta = f"{a - b:+.3f}" if a is not None and b is not None else "-"
            lines.append(f"- {name}: {key}: before {_fmt(b, '{:.3f}')}, after {_fmt(a, '{:.3f}')}, change {delta}")
    if not any_val:
        lines.append("(no validation metrics in the logs)")
    lines += ["", "## How to read this", "",
              "One seed and 8 episodes per step: a change smaller than the step-to-step wobble in the tables above is noise.",
              "This run can say whether the two algorithms behave differently in a way worth spending a multi-seed run on,",
              "not which one is better."]
    return lines


def write_csv(path: str, runs: Dict[str, Dict[int, Dict[str, float]]]) -> None:
    keys = [k for _, k, _ in COLUMNS]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "step"] + keys)
        for name, steps in runs.items():
            for s in training_steps(steps):
                w.writerow([name, s] + [steps[s].get(k, "") for k in keys])


def write_plot(path: str, runs: Dict[str, Dict[int, Dict[str, float]]]) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    panels = [("episode/reward/mean", "episode reward"), ("episode/valid_action_ratio", "valid moves"),
              ("episode/success_rate", "success rate"), ("episode/length/mean", "episode length")]
    fig, axes = plt.subplots(1, len(panels), figsize=(16, 3.4))
    for ax, (key, title) in zip(axes, panels):
        for name, steps in runs.items():
            rows = [s for s in training_steps(steps) if key in steps[s]]
            ax.plot(rows, [steps[s][key] for s in rows], marker="o", ms=3, label=name)
        ax.set_title(title)
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return True


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--grpo", help="train.log of the GRPO run")
    p.add_argument("--gigpo", help="train.log of the GiGPO run")
    p.add_argument("--out-dir", default=".", help="where to write poc15_summary.md, poc15_metrics.csv and poc15_curves.png")
    args = p.parse_args(argv)
    if not (args.grpo or args.gigpo):
        p.error("give at least one of --grpo and --gigpo")

    runs: Dict[str, Dict[int, Dict[str, float]]] = {}
    for name, path in (("GRPO", args.grpo), ("GiGPO", args.gigpo)):
        if path:
            runs[name] = parse_log(path)
            if not training_steps(runs[name]):
                print(f"{name}: no training steps found in {path}", file=sys.stderr)
                return 1

    os.makedirs(args.out_dir, exist_ok=True)
    lines = ["# 15-step proof of concept", ""]
    for name, steps in runs.items():
        lines += run_table(name, steps) + [""]
    lines += summary_lines(runs)
    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.out_dir, "poc15_summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    write_csv(os.path.join(args.out_dir, "poc15_metrics.csv"), runs)
    plotted = write_plot(os.path.join(args.out_dir, "poc15_curves.png"), runs)
    print(text)
    print(f"Wrote poc15_summary.md and poc15_metrics.csv" + (" and poc15_curves.png" if plotted else " (matplotlib not installed: no picture)") + f" to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())