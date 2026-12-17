MODEL_ID=Qwen/Qwen3-4B
declare -A NUM_GPUS=([grpo]=2 [sdpo]=2 [sdft]=2 [opsd]=2 [tip]=2 [tropd]=2 [s3opsd]=2)
ATTN_IMPLEMENTATION=flash_attention_2
declare -A PER_DEVICE_BATCH=([grpo]=1 [sdpo]=4 [sdft]=4 [opsd]=4 [tip]=4 [tropd]=4 [s3opsd]=16)
declare -A VLLM_GPU_MEMORY=([grpo]=0.19 [sdpo]=0.075 [sdft]=0.075 [opsd]=0.075 [tip]=0.075 [tropd]=0.075 [s3opsd]=0.12)
declare -A VLLM_KV_CACHE=([sdpo]=6 [sdft]=6 [opsd]=6 [tip]=6 [tropd]=6)
BASELINE_LEARNING_RATE=5.0e-6
S3OPSD_BLOCK_SIZE=512
