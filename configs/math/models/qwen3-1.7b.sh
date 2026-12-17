MODEL_ID=Qwen/Qwen3-1.7B
declare -A NUM_GPUS=([grpo]=1 [sdpo]=1 [sdft]=1 [opsd]=1 [tip]=1 [tropd]=1 [s3opsd]=1)
ATTN_IMPLEMENTATION=flash_attention_2
declare -A PER_DEVICE_BATCH=([grpo]=1 [sdpo]=8 [sdft]=4 [opsd]=4 [tip]=4 [tropd]=4 [s3opsd]=32)
declare -A VLLM_GPU_MEMORY=([grpo]=0.26 [sdpo]=0.065 [sdft]=0.065 [opsd]=0.065 [tip]=0.065 [tropd]=0.065 [s3opsd]=0.08)
declare -A VLLM_KV_CACHE=([sdpo]=10 [sdft]=10 [opsd]=10 [tip]=10 [tropd]=10)
BASELINE_LEARNING_RATE=5.0e-6
S3OPSD_BLOCK_SIZE=512
