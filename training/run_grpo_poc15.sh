#!/usr/bin/env bash
# training/run_grpo_poc15.sh
# ===========================
# The 15-step proof of concept, GRPO arm. The question it answers is narrow and cheap to ask
# before the real multi-seed runs: with everything else identical, does the step-level credit
# of GiGPO move the training signal away from GRPO at all, on this task, with this model?
# It is not a result to report. 15 steps on one seed cannot show that one algorithm is better.
#
# It is the smoke-test recipe (run_grpo_smoke_test.sh) with only these changes:
#   - 4 cases per step instead of 2, and 15 steps instead of 1. Four is one of each task
#     (easy, medium, hard, crisis); with 2 the batch would only ever hold easy and medium.
#   - env.max_steps=20 instead of 8. Eight cannot reach any milestone worth learning from; the
#     per-task limits (20 to 35) would cost about twice the compute.
#   - Validation: 4 episodes (one per task) before step 1 and after step 15, nothing in between.
#   - A checkpoint every step, written where CKPT_ROOT points, and the same command resumes.
#   - gpu_memory_utilization 0.3 instead of 0.4. The smoke run reserved 14.76 GB of the T4's
#     15 GB (12.08 GB in use); prompts here run up to about 1030 tokens instead of 842, and
#     this setting only changes how much memory vLLM sets aside, not what is computed.
#   - The group size stays 2, the learning rate, LoRA, KL and batch settings stay as they were.
#
# Both algorithms train from the same start, on the same four tasks, with the same seed.
# run_gigpo_poc15.sh differs from this file only in the lines that are about the algorithm
# (test_poc_scripts.py checks that).
#
# Run from the Meridian repo root:
#   CKPT_ROOT=/content/drive/MyDrive/meridian_runs bash training/run_grpo_poc15.sh
# If the session ends, run the same command again: it resumes from the last saved step.
#
# Settings you can override with environment variables (defaults are the proof-of-concept values):
#   TOTAL_STEPS=15  CASES_PER_STEP=4  GROUP_SIZE=2  MAX_EPISODE_STEPS=20  VAL_CASES=4
#   SEED=0  RUN_TAG=poc15  GPU_MEM_UTIL=0.3  ENGINE=vllm  ACTION_MENU=filtered (or full)
# CKPT_ROOT is required (no default): the script stops if it is not set.
# Extra arguments are passed on to Hydra as overrides.

set -euo pipefail
source "$(dirname "$0")/ckpt_utils.sh"

TOTAL_STEPS=${TOTAL_STEPS:-15}
CASES_PER_STEP=${CASES_PER_STEP:-4}
GROUP_SIZE=${GROUP_SIZE:-2}
MAX_EPISODE_STEPS=${MAX_EPISODE_STEPS:-20}
VAL_CASES=${VAL_CASES:-4}
SEED=${SEED:-0}
RUN_TAG=${RUN_TAG:-poc15}
# CKPT_ROOT must be set on purpose. A default here once let a fresh Colab session start from step 0
# in a folder that disappears with the session, while the real checkpoints sat on Drive.
: "${CKPT_ROOT:?CKPT_ROOT is not set. Set it to the folder that holds your runs, for example /content/drive/MyDrive/meridian_runs}"
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.3}
ENGINE=${ENGINE:-vllm}
# "filtered" lists only the actions that are useful now; "full" lists every action of the case, so the model
# has to work out the order itself. Give a "full" run its own RUN_TAG: the run folder is named after the tag
# only, so with the same tag it would resume the checkpoints of the "filtered" run.
ACTION_MENU=${ACTION_MENU:-filtered}
# Do NOT add actor_rollout_ref.rollout.seed here. verl copies every rollout setting whose name matches a vLLM
# sampling argument into each request, so a seed would become a fixed per-request seed: identical prompts
# would then get identical answers, within a group and from step to step (the 3-step GiGPO check showed it).
# Known limit instead: the sampler restarts from its default seed on every launch, so the first step after a
# resume can repeat the previous session's first draw. summarize_run.py flags such steps.
export VLLM_ATTENTION_BACKEND=TRITON_ATTN

EXP="grpo_${RUN_TAG}"
REPO_ROOT=$(pwd)
DATA_DIR="$HOME/data/meridian_${RUN_TAG}"
RUN_DIR="$CKPT_ROOT/$EXP"
CKPT_DIR="$RUN_DIR/checkpoints"
LOG_FILE="$RUN_DIR/train.log"
mkdir -p "$CKPT_DIR"

# The verl data loader only needs the right NUMBER of rows (see prepare_meridian_data.py):
# one row per case per step, so one pass over the data is exactly TOTAL_STEPS steps.
TRAIN_ROWS=$(( CASES_PER_STEP * TOTAL_STEPS ))

if has_checkpoint "$CKPT_DIR"; then
    # The model is already partly trained: a validation now would measure step N, not the starting
    # point, and cost another quarter of an hour of the session.
    prune_checkpoints "$CKPT_DIR"
    VAL_BEFORE=False
    echo "[run] $EXP: resuming from step $(latest_step "$CKPT_DIR") of $TOTAL_STEPS" | tee -a "$LOG_FILE"
else
    VAL_BEFORE=True
    echo "[run] $EXP: starting from step 0 of $TOTAL_STEPS" | tee -a "$LOG_FILE"
fi

python3 training/prepare_meridian_data.py \
    --train-size $TRAIN_ROWS \
    --val-size $VAL_CASES \
    --out-dir $DATA_DIR

set -x
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$DATA_DIR/train.parquet \
    data.val_files=$DATA_DIR/val.parquet \
    data.train_batch_size=$CASES_PER_STEP \
    data.val_batch_size=$VAL_CASES \
    data.max_prompt_length=2048 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    +data.dataloader_num_workers=0 \
    actor_rollout_ref.model.path=Qwen/Qwen3-0.6B \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.lora_alpha=32 \
    +actor_rollout_ref.model.override_config._attn_implementation=sdpa \
    actor_rollout_ref.actor.optim.lr=3e-6 \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.actor.ppo_mini_batch_size=4 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    +actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.dtype=float16 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEM_UTIL \
    actor_rollout_ref.rollout.max_num_batched_tokens=2560 \
    actor_rollout_ref.rollout.max_num_seqs=16 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    +actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    env.env_name=meridian/WorkforceEnv \
    env.seed=$SEED \
    env.max_steps=$MAX_EPISODE_STEPS \
    env.history_length=5 \
    env.rollout.n=$GROUP_SIZE \
    env.resources_per_worker.num_cpus=0.1 \
    +env.meridian.task_pool=[easy,medium,hard,crisis] \
    +env.meridian.action_menu=$ACTION_MENU \
    +ray_init.runtime_env.working_dir=$REPO_ROOT \
    +ray_init.runtime_env.worker_process_setup_hook=training.patch_env_registry.apply_patch \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name='meridian' \
    trainer.experiment_name=$EXP \
    trainer.default_local_dir=$CKPT_DIR \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=1 \
    trainer.max_actor_ckpt_to_keep=2 \
    trainer.resume_mode=auto \
    trainer.test_freq=$TOTAL_STEPS \
    trainer.total_epochs=1 \
    trainer.total_training_steps=$TOTAL_STEPS \
    trainer.val_before_train=$VAL_BEFORE "$@" 2>&1 | tee -a "$LOG_FILE"