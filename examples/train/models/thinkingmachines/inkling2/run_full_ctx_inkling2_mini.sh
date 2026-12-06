set -x

# Long-context trainer check for Inkling 2 Mini on one 8xH100 / 8xB200 node: NUM_DUMMY_STEPS GSPO + LoRA training steps
# (logprob forward + update) on dummy rollouts of SEQ_LEN tokens each (prompt MAX_PROMPT_LENGTH + response), no vLLM.
# Adapted from examples/train_scripts/full_context/run_full_ctx_megatron.sh; finds the longest row the trainer fits.
#
#   DATA_DIR=$HOME/data/dapo bash examples/train/algorithms/dapo/prepare_dapo_data.sh
#   MODEL_PATH=/path/to/Inkling-2-Mini SEQ_LEN=131072 \
#     bash examples/train/models/thinkingmachines/inkling2/run_full_ctx_inkling2_mini.sh
#
# Defaults: TP8 + sequence parallelism, EP8, full recompute of every layer run, the fused (chunked) LM-head log-probs
# (which apply the final logit softcap and padded-vocabulary mask), LoRA rank 128 on every linear. Every knob is an env
# var; "$@" appends overrides. The trainer's peak memory is logged per step (memory/*); a colocated run also keeps a
# sleeping vLLM engine on every GPU, so leave that much headroom.

MODEL_PATH="${MODEL_PATH:-thinkingmachines/Inkling-2-Mini}"
DATA_DIR="${DATA_DIR:-$HOME/data/dapo}"
TRAIN_FILE="$DATA_DIR/dapo-math-17k-cleaned.parquet"
TEST_FILE="$DATA_DIR/aime-2024-cleaned.parquet"

NUM_GPUS_PER_NODE="${NUM_GPUS_PER_NODE:-8}"
NUM_DUMMY_STEPS="${NUM_DUMMY_STEPS:-2}"
LOGGER="${LOGGER:-console}"

SEQ_LEN="${SEQ_LEN:-131072}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
MAX_RESPONSE_LENGTH=$((SEQ_LEN - MAX_PROMPT_LENGTH))
# One prompt x N_SAMPLES_PER_PROMPT rows per step, one row per microbatch.
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1}"
N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-2}"
MAX_TOKENS_PER_MICROBATCH="${MAX_TOKENS_PER_MICROBATCH:-$SEQ_LEN}"

MEGATRON_TP="${MEGATRON_TP:-8}"
MEGATRON_EP="${MEGATRON_EP:-8}"
RECOMPUTE_NUM_LAYERS="${RECOMPUTE_NUM_LAYERS:-1}"
FUSED_LM_HEAD="${FUSED_LM_HEAD:-true}"
LORA_RANK="${LORA_RANK:-128}"
LORA_ALPHA="${LORA_ALPHA:-32}"

RUN_NAME="${RUN_NAME:-inkling2_mini_fullctx${SEQ_LEN}_tp${MEGATRON_TP}_ep${MEGATRON_EP}_rc${RECOMPUTE_NUM_LAYERS}_lora${LORA_RANK}}"

uv run --isolated --extra megatron -m examples.train_scripts.full_context.main_full_ctx \
  data.train_data="['$TRAIN_FILE']" \
  data.val_data="['$TEST_FILE']" \
  trainer.num_dummy_steps=$NUM_DUMMY_STEPS \
  trainer.skip_inference_engines=true \
  trainer.dummy_length_distribution=max \
  trainer.dummy_token_source=dataset \
  trainer.strategy=megatron \
  trainer.algorithm.advantage_estimator="grpo" \
  trainer.algorithm.policy_loss_type="gspo" \
  trainer.algorithm.loss_reduction="sequence_mean" \
  trainer.algorithm.use_kl_loss=false \
  trainer.policy.model.path="$MODEL_PATH" \
  trainer.policy.language_model_only=true \
  trainer.ref.language_model_only=true \
  generator.inference_engine.language_model_only=true \
  trainer.policy.model.lora.rank=$LORA_RANK \
  trainer.policy.model.lora.alpha=$LORA_ALPHA \
  trainer.policy.model.lora.target_modules=all-linear \
  trainer.policy.megatron_config.lora_config.merge_lora=false \
  trainer.policy.megatron_config.lora_config.normalize_moe_lora=true \
  trainer.placement.colocate_all=false \
  trainer.placement.policy_num_nodes=1 \
  trainer.placement.policy_num_gpus_per_node=$NUM_GPUS_PER_NODE \
  trainer.policy.megatron_config.tensor_model_parallel_size=$MEGATRON_TP \
  trainer.policy.megatron_config.pipeline_model_parallel_size=1 \
  trainer.policy.megatron_config.context_parallel_size=1 \
  trainer.policy.megatron_config.expert_model_parallel_size=$MEGATRON_EP \
  trainer.policy.megatron_config.expert_tensor_parallel_size=1 \
  trainer.policy.megatron_config.moe_token_dispatcher_type="alltoall" \
  trainer.policy.megatron_config.ddp_config.grad_reduce_in_fp32=true \
  trainer.policy.megatron_config.transformer_config_kwargs.gradient_accumulation_fusion=false \
  trainer.policy.megatron_config.transformer_config_kwargs.recompute_granularity="full" \
  trainer.policy.megatron_config.transformer_config_kwargs.recompute_method="uniform" \
  trainer.policy.megatron_config.transformer_config_kwargs.recompute_num_layers=$RECOMPUTE_NUM_LAYERS \
  trainer.policy.optimizer_config.lr=1e-5 \
  trainer.policy.optimizer_config.max_grad_norm=1.0 \
  trainer.policy.optimizer_config.weight_decay=0.0 \
  trainer.remove_microbatch_padding=true \
  trainer.use_expandable_segments=true \
  trainer.fused_lm_head_logprob=$FUSED_LM_HEAD \
  trainer.logprobs_chunk_size=1024 \
  trainer.max_tokens_per_microbatch=$MAX_TOKENS_PER_MICROBATCH \
  trainer.micro_forward_batch_size_per_gpu=1 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.train_batch_size=$TRAIN_BATCH_SIZE \
  trainer.policy_mini_batch_size=$TRAIN_BATCH_SIZE \
  trainer.update_epochs_per_batch=1 \
  trainer.epochs=1 \
  trainer.max_prompt_length=$MAX_PROMPT_LENGTH \
  trainer.ckpt_interval=0 \
  trainer.resume_mode=null \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.num_engines=1 \
  generator.inference_engine.tensor_parallel_size=1 \
  generator.max_input_length=$MAX_PROMPT_LENGTH \
  generator.sampling_params.max_generate_length=$MAX_RESPONSE_LENGTH \
  generator.n_samples_per_prompt=$N_SAMPLES_PER_PROMPT \
  environment.env_class=aime \
  trainer.logger="$LOGGER" \
  trainer.project_name="inkling2_fullctx" \
  trainer.run_name="$RUN_NAME" \
  "$@"
