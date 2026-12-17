MODEL_ID=google/gemma-4-E2B-it
declare -A NUM_GPUS=([sdpo]=1 [sdft]=1 [opsd]=1 [tip]=1 [tropd]=1 [s3opsd]=2)
ATTN_IMPLEMENTATION=sdpa
declare -A PER_DEVICE_BATCH=([sdpo]=8 [sdft]=8 [opsd]=8 [tip]=8 [tropd]=8 [s3opsd]=8)
declare -A VLLM_GPU_MEMORY=([sdpo]=0.14 [sdft]=0.14 [opsd]=0.14 [tip]=0.14 [tropd]=0.14 [s3opsd]=0.14)
declare -A VLLM_KV_CACHE=([sdpo]=24 [sdft]=24 [opsd]=24 [tip]=24 [tropd]=24)
BASELINE_LEARNING_RATE=1.0e-6
S3OPSD_BLOCK_SIZE=256
