<div align="center">

# S³-OPSD: Sparse, Stable and Speedy On-Policy Self-Distillation

**Hoigi Seo** &nbsp;&nbsp; **Byung Hyun Lee** &nbsp;&nbsp; **Min-hwan Oh** &nbsp;&nbsp; **Se Young Chun**

Seoul National University, Republic of Korea

[![Paper](https://img.shields.io/badge/Paper-OpenReview-8c1b13?style=flat-square)](https://openreview.net/forum?id=8gRfzWnWMZ)
[![ICLR](https://img.shields.io/badge/ICLR%202027-Under%20Review-6f42c1?style=flat-square)](https://openreview.net/forum?id=8gRfzWnWMZ)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![vLLM](https://img.shields.io/badge/vLLM-0.25-30A2FF?style=flat-square)](https://github.com/vllm-project/vllm)

</div>

<p align="center">
  <img src="assets/teaser.png" width="90%" alt="AIME24 Avg@8 of Qwen3-1.7B against training steps and wall-clock time">
</p>

S³-OPSD is an on-policy self-distillation (OPSD) method. It supervises one token per block of each
rollout, chosen by an advantage-variance proxy, updates the student with SGD, and smooths the teacher
target toward the initial policy. On Qwen3 and Gemma4 models trained on OpenThoughts-30K, it matches or
outperforms GRPO, SDPO, SDFT, OPSD, TIP and TrOPD on AIME24, AIME25 and HMMT25, remains stable over 500
steps, and reduces training time by up to 13× relative to GRPO and 3× relative to OPSD at matched
effective batch size.

## Method

OPSD distills a teacher $`q_t(a)=p_{\theta'}(a\mid s_t,c)`$, the model conditioned on privileged
context $c$ such as a reference solution, into the student $`p_t(a)=p_\theta(a\mid s_t)`$ with a
forward KL at every position of the student's rollout.

### Sparse token selection

With the teacher viewed as a reward-guided Doob-$h$ transform of the student, forward-KL distillation
is, to first order, an all-action policy-gradient update. The importance of a state is defined as the
variance of next-token advantages, $`C_t=\mathrm{Var}_{a\sim p_t}[A_t(a)]`$. S³-OPSD scores each
position with the proxy

$$\phi_t(a)=\frac{q_t(a)-p_t(a)}{q_t(a)+p_t(a)},\qquad S_t=\mathrm{Var}_{a\sim p_t}\big[\phi_t(a)\big],$$

which is bounded above and below in terms of $C_t$ and requires only $p_t$ and $q_t$. Each rollout is
split into blocks of $B$ tokens, and the position with the largest $S_t$ in each block is supervised.

<p align="center">
  <img src="assets/token_selection.png" width="90%" alt="Importance scores and blockwise selection">
</p>

<sub>Qwen3-1.7B, 2,048 on-policy rollouts. (a) Mean $S_t$ and student entropy by position.
(b) Positions selected by score-only and blockwise selection at an equal budget. (c) $S_t$ along two
rollouts, with selected positions marked.</sub>

### SGD

The student is updated with SGD without momentum. With OPSD and SDFT on Qwen3-1.7B, SGD leaves 88.2%
and 84.1% of the trainable parameters within $10^{-5}$ of their initial values, against 2.7% and 1.6%
with AdamW. Consecutive gradients stay aligned (mean cosine similarity 0.61 and 0.78 after step 100,
against 0.04 and 0.32), the parameters move less from initialization, and AIME24 accuracy degrades
less over 500 steps.

<p align="center">
  <img src="assets/sgd_sparsity.png" width="90%" alt="Parameter sparsity, gradient alignment, displacement and accuracy under SGD and AdamW">
</p>

<sub>OPSD and SDFT on Qwen3-1.7B with SGD (learning rate $10^{-2}$) and AdamW ($5\times10^{-6}$).
(a) Fraction of parameters within $10^{-5}$ of initialization. (b) Cosine similarity of consecutive
gradients. (c) Distance from initialization. (d) AIME24 accuracy.</sub>

### Target smoothing

At the selected positions, the distillation target is a normalized geometric mixture of the EMA
teacher and the fixed initial policy, which limits the gap between the teacher and the student as the
teacher changes during training. The loss is the forward KL over the selected positions, with each
vocabulary term capped. The implementation is in `s3opsd/`.

## Results

Avg@12 averaged over AIME24, AIME25 and HMMT25 after 500 training steps on OpenThoughts-30K.

| Method | Qwen3-1.7B | Qwen3-4B | Qwen3-8B | Gemma4-2B | Gemma4-4B |
|---|:-:|:-:|:-:|:-:|:-:|
| Base (Instruct) | 34.81 | 60.74 | 62.13 | 31.30 | 38.24 |
| GRPO | 35.19 | 60.19 | 63.15 | – | – |
| SDPO | 17.04 | 11.02 | 54.82 | 19.81 | 36.67 |
| SDFT | 0.00 | 0.00 | 0.00 | 8.80 | 26.67 |
| OPSD | 29.35 | 30.37 | 21.57 | 29.45 | 38.80 |
| TIP | 29.53 | 50.56 | 57.50 | 27.59 | 37.96 |
| TrOPD | 29.17 | 52.31 | 57.87 | 28.33 | 38.52 |
| **S³-OPSD** | **39.63** | **65.46** | **65.74** | **32.13** | **41.85** |

## Installation

```bash
git clone https://github.com/Hyun1A/S3-OPSD.git && cd S3-OPSD
conda create -n s3opsd python=3.10 -y && conda activate s3opsd
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip install flash-attn==2.8.3.post1 --no-build-isolation
source env.sh
```

`env.sh` limits each training process, including its vLLM rollout engine, to 80 GB of GPU memory
(`GPU_MEMORY_BUDGET_GB`). For other GPU sizes, adjust `VLLM_GPU_MEMORY` and `VLLM_KV_CACHE` in
`configs/math/models/<model>.sh`. Set `MODEL_PATH` to load a model from a local directory.

## Data

```bash
bash scripts/setup/prepare_data.sh
```

This writes to `data/` the math training schedule (the 16,000 OpenThoughts-30K prompts listed in
`data/math/train_pids.txt`), AIME24, AIME25 and HMMT25, and the multi-task training mixture and
evaluation sets, all downloaded from the Hugging Face Hub.

## Mathematical Reasoning

```bash
bash scripts/math/train.sh <grpo|sdpo|sdft|opsd|tip|tropd|s3opsd> <qwen3-1.7b|qwen3-4b|qwen3-8b|gemma4-e2b|gemma4-e4b>
bash scripts/math/evaluate.sh <model> <run directory | base> [steps]
```

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/math/train.sh s3opsd qwen3-1.7b
CUDA_VISIBLE_DEVICES=0 bash scripts/math/evaluate.sh qwen3-1.7b runs/math/qwen3-1.7b/s3opsd "100 300 500"
```

All methods train a rank-64 LoRA adapter for 500 steps with 32 rollouts per step. Method settings are
in `configs/math/<method>.yaml`, and per-model GPU count, batch size, vLLM memory and block size in
`configs/math/models/<model>.sh`. TrOPD first needs `bash scripts/math/generate_tropd_rollouts.sh
<model>`. Evaluation merges the LoRA checkpoints and writes Avg@12, Pass@12 and Maj@12 to
`results/math/`.

## Multi-task Learning

```bash
bash scripts/multitask/train.sh <sft|sdpo|sdft|opsd|tip|tropd|s3opsd>
bash scripts/multitask/evaluate.sh <method | base> [comma-separated steps]
```

Qwen3-1.7B is fully fine-tuned for 500 steps on ToolACE, Tox21, MedCalc-Bench, GSM8K,
sql-create-context, FinQA and CommonGen, and evaluated with greedy decoding on their held-out splits
and on Hermes function calling, SciKnowEval physics, MedQA, MATH-500, HumanEval+, ConvFinQA and
WinoGrande.

## Citation

```bibtex
@misc{seo2026s3opsd,
  title  = {{S$^3$-OPSD}: Sparse, Stable and Speedy On-Policy Self-Distillation},
  author = {Seo, Hoigi and Lee, Byung Hyun and Oh, Min-hwan and Chun, Se Young},
  year   = {2026},
  note   = {Under review at ICLR 2027},
  url    = {https://openreview.net/forum?id=8gRfzWnWMZ}
}
```

## License

`opd/trainers/opsd_trainer.py` is adapted from [Hugging Face TRL](https://github.com/huggingface/trl)
(Apache-2.0). Datasets and models keep their own licenses.
