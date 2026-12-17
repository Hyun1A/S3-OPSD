MODEL_ID=Qwen/Qwen3-8B
declare -A NUM_GPUS=([grpo]=4 [sdpo]=4 [sdft]=4 [opsd]=4 [tip]=4 [tropd]=4 [s3opsd]=4)
ATTN_IMPLEMENTATION=flash_attention_2
declare -A PER_DEVICE_BATCH=([grpo]=1 [sdpo]=4 [sdft]=2 [opsd]=2 [tip]=2 [tropd]=2 [s3opsd]=8)
declare -A VLLM_GPU_MEMORY=([grpo]=0.155 [sdpo]=0.09 [sdft]=0.09 [opsd]=0.09 [tip]=0.09 [tropd]=0.09 [s3opsd]=0.12)
declare -A VLLM_KV_CACHE=([sdpo]=6 [sdft]=6 [opsd]=6 [tip]=6 [tropd]=6)
BASELINE_LEARNING_RATE=5.0e-6
S3OPSD_BLOCK_SIZE=512
