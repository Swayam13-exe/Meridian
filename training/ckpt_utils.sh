#!/usr/bin/env bash
# training/ckpt_utils.sh
# =======================
# Small helpers the 15-step run scripts source so a run can be stopped (a Colab
# session ending, a Kaggle 9-hour limit) and started again from the same command.
#
# How verl-agent stores a run: <dir>/global_step_N/ holds the actor weights, the optimizer
# state and the data loader position for step N, and <dir>/latest_checkpointed_iteration.txt
# names the newest complete one. The tracker file is written AFTER the folder, so a folder
# with a higher number than the tracker is a save that was cut off and must not be used.
#
# verl-agent only deletes old checkpoints that the CURRENT process saved, so after every
# restart the previous session's last checkpoints stay behind. At about a gigabyte each
# they would fill a free Google Drive within a few sessions; prune_checkpoints clears them.

# Prints the step the tracker file names, or nothing if there is no tracker.
latest_step() {
    local f="$1/latest_checkpointed_iteration.txt"
    if [ -f "$f" ]; then
        tr -d '[:space:]' < "$f"
    fi
    return 0
}

# Succeeds if <dir> holds a complete checkpoint that the tracker file points at.
has_checkpoint() {
    local dir="$1" step
    step=$(latest_step "$dir")
    if [ -n "$step" ] && [ -d "$dir/global_step_$step" ]; then
        return 0
    fi
    return 1
}

# Deletes checkpoint folders that are newer than the tracker (cut-off saves) and keeps only the
# <keep> newest of the rest (default 2: the newest, plus one older one in case it is damaged).
prune_checkpoints() {
    local dir="$1" keep="${2:-2}" step n i
    [ -n "$dir" ] && [ -d "$dir" ] || return 0
    step=$(latest_step "$dir")
    [ -n "$step" ] || return 0          # no tracker: nothing is known to be complete, delete nothing
    local all=()
    while IFS= read -r n; do
        [ -n "$n" ] && all+=("$n")
    done < <(find "$dir" -maxdepth 1 -type d -name 'global_step_*' | sed 's/.*global_step_//' | grep -E '^[0-9]+$' | sort -n)
    local complete=()
    for n in "${all[@]}"; do
        if [ "$n" -gt "$step" ]; then
            echo "[ckpt] removing unfinished save global_step_$n"
            rm -rf "$dir/global_step_$n"
        else
            complete+=("$n")
        fi
    done
    local extra=$(( ${#complete[@]} - keep ))
    for (( i = 0; i < extra; i++ )); do
        echo "[ckpt] removing old checkpoint global_step_${complete[$i]}"
        rm -rf "$dir/global_step_${complete[$i]}"
    done
    return 0
}