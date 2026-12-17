MODEL_ID=google/gemma-4-E4B-it
declare -A NUM_GPUS=([sdpo]=1 [sdft]=1 [opsd]=1 [tip]=1 [tropd]=1 [s3opsd]=2)
ATTN_IMPLEMENTATION=sdpa
declare -A PER_DEVICE_BATCH=([sdpo]=8 [sdft]=8 [opsd]=8 [tip]=8 [tropd]=8 [s3opsd]=8)
declare -A VLLM_GPU_MEMORY=([sdpo]=0.16 [sdft]=0.16 [opsd]=0.16 [tip]=0.16 [tropd]=0.16 [s3opsd]=0.16)
declare -A VLLM_KV_CACHE=([sdpo]=28 [sdft]=28 [opsd]=28 [tip]=28 [tropd]=28)
BASELINE_LEARNING_RATE=1.0e-6
S3OPSD_BLOCK_SIZE=256
