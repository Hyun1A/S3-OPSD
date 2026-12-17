<div align="center">

# S³-OPSD: Sparse, Stable and Speedy On-Policy Self-Distillation

**Hoigi Seo** &nbsp;&nbsp; **Byung Hyun Lee** &nbsp;&nbsp; **Min-hwan Oh** &nbsp;&nbsp; **Se Young Chun**

Seoul National University, Republic of Korea

[![Paper](https://img.shields.io/badge/Paper-OpenReview-8c1b13?style=flat-square)](https://openreview.net/forum?id=8gRfzWnWMZ)
[![ICLR](https://img.shields.io/badge/ICLR%202027-Under%20Review-6f42c1?style=flat-square)](https://openreview.net/forum?id=8gRfzWnWMZ)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![vLLM](https://img.shields.io/badge/vLLM-0.25-30A2FF?style=flat-square)](https://github.com/vllm-project/vllm)

**[Paper](https://openreview.net/forum?id=8gRfzWnWMZ)** &nbsp;|&nbsp; **[Code](https://github.com/Hyun1A/S3-OPSD)**

</div>

<p align="center">
  <img src="assets/teaser.png" width="90%" alt="AIME24 accuracy of Qwen3-1.7B against training steps and wall-clock time">
</p>

**S³-OPSD** makes on-policy self-distillation (OPSD) sparse, stable and speedy. The model is its own
teacher once it sees a reference solution as privileged context. S³-OPSD supervises only the most
informative token in each block of a rollout, updates the student with plain SGD, and smooths the
teacher target toward the initial policy. Across Qwen3 and Gemma4 models it matches or outperforms
GRPO, SDPO, SDFT, OPSD, TIP and TrOPD on AIME24, AIME25 and HMMT25, stays stable over 500 training
steps, and trains up to 13× faster than GRPO and 3× faster than OPSD at matched effective batch size.

---

## Method

Let $`p_t(a)=p_\theta(a\mid s_t)`$ be the student and $`q_t(a)=p_{\theta'}(a\mid s_t,c)`$ the teacher, the same
model conditioned on privileged context $c$. OPSD minimizes the forward KL
$`\frac{1}{T}\sum_t\sum_a q_t(a)\log\frac{q_t(a)}{p_t(a)}`$ at every position of the student's rollout,
which is costly and can collapse during extended training. S³-OPSD changes three things.

**Sparse token selection.** Viewing the teacher as a reward-guided Doob-$h$ transform of the student,
forward-KL distillation recovers an all-action policy-gradient update to first order. The importance
of a state is then the variance of next-token advantages, $`C_t=\mathrm{Var}_{a\sim p_t}[A_t(a)]`$, and the
paper derives a proxy that needs no value estimates or extra rollouts and is bounded above and below
by $C_t$:

$$\phi_t(a)=\frac{q_t(a)-p_t(a)}{q_t(a)+p_t(a)},\qquad S_t=\mathrm{Var}_{a\sim p_t}\big[\phi_t(a)\big].$$

Each rollout is split into blocks of $B$ tokens and only the highest-$S_t$ position of each block is
supervised, which keeps coverage over the whole trajectory while prioritizing consequential decisions.

<p align="center">
  <img src="assets/token_selection.png" width="90%" alt="Importance scores and blockwise selection">
</p>

**SGD for sparse updates.** SGD without momentum leaves most parameters near their initial values,
keeps consecutive gradients aligned and limits displacement from initialization, which avoids the
late-training degradation seen with AdamW.

**Target smoothing.** At the selected states the target is a normalized geometric mixture of the EMA
teacher and the fixed initial policy,
$`q_t\propto p_{\theta_\mathrm{ref}}^{\,\beta}\,p_{\theta'}^{\,1-\beta}`$, which limits teacher–student
discrepancy. The trained loss is the forward KL restricted to the selected set $\mathcal{S}$, with each
vocabulary term capped at $\tau$:

$$\mathcal{L}=\frac{1}{|\mathcal{S}|}\sum_{t\in\mathcal{S}}\sum_{a}\min\Big\lbrace q_t(a)\log\frac{q_t(a)}{p_t(a)},\ \tau\Big\rbrace.$$

Scoring runs without gradients on hidden states and applies the LM head in chunks, so the full logit
tensor is never materialized. Because gradients flow only through the selected positions, the
training pass is much cheaper than in dense OPSD; on Qwen3-1.7B all 32 rollouts of a step fit in a
single micro-batch.

| Component | Code |
|---|---|
| Importance proxy $S_t$ and blockwise selection | `s3opsd/selection.py` |
| Scoring pass, smoothed target, sparse forward KL | `s3opsd/trainer.py` (`S3OPSDTrainer`) |
| Padding-free packing for the scoring pass | `s3opsd/packing.py` |
| On-policy self-distillation (vLLM rollouts, EMA / fixed teacher) | `opd/trainers/opsd_trainer.py` |
| Divergences with a per-entry cap | `opd/objectives/divergences.py`, `opd/objectives/distillation_loss.py` |

---

## Results

Avg@12 averaged over AIME24, AIME25 and HMMT25 after 500 training steps on OpenThoughts-30K.
Per-benchmark results at steps 100, 300 and 500 are in the paper.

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

---

## Installation

```bash
git clone https://github.com/Hyun1A/S3-OPSD.git && cd S3-OPSD
conda create -n s3opsd python=3.10 -y && conda activate s3opsd
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip install flash-attn==2.8.3.post1 --no-build-isolation
source env.sh
```

`requirements.txt` pins the versions used for the paper results (transformers 5.14.1, TRL 1.9.2,
vLLM 0.25.1, PEFT 0.20.0). Models are loaded from the Hugging Face Hub; set `MODEL_PATH` to use a
local copy. Every script sources `env.sh`, so it only needs to be sourced for running modules by hand.

`env.sh` limits each training process to 80 GB of GPU memory (`GPU_MEMORY_BUDGET_GB`), the budget used
in the paper. The limit covers both the trainer and the vLLM rollout engine that shares its GPU. On
GPUs with a different memory size, adjust the vLLM memory share and KV-cache size of each method
(`VLLM_GPU_MEMORY` and `VLLM_KV_CACHE` in `configs/math/models/<model>.sh`).

---

## Data

```bash
bash scripts/setup/prepare_data.sh
```

This downloads everything from the Hugging Face Hub and writes:

```
data/
├── math/
│   ├── train_pids.txt              16,000 training prompts in training order (included)
│   ├── train_schedule.jsonl        those prompts from siyanzhao/Openthoughts_math_30k_opsd
│   └── benchmarks/                 AIME24, AIME25 and HMMT25, saved with datasets.save_to_disk
└── multitask/
    ├── train/mixture.jsonl         500 steps × 32 prompts drawn from the seven training tasks
    └── <task>/eval.jsonl           evaluation sets of the seven training tasks and seven unseen benchmarks
```

Each training example carries the question shown to the student and the reference solution shown to
the teacher; for mathematical reasoning this is the DeepSeek-R1 reasoning trace of OpenThoughts-30K.
The benchmark rows are hashed and compared against the snapshot evaluated in the paper, and a warning
is printed if the Hub version has changed.

The multi-task setting trains on ToolACE, Tox21, MedCalc-Bench, GSM8K, sql-create-context, FinQA and
CommonGen, and evaluates on their held-out splits (seen) and on Hermes function calling, SciKnowEval
physics, MedQA, MATH-500, HumanEval+, ConvFinQA and WinoGrande (unseen).

---

## Mathematical Reasoning

```bash
bash scripts/math/train.sh <grpo|sdpo|sdft|opsd|tip|tropd|s3opsd> <qwen3-1.7b|qwen3-4b|qwen3-8b|gemma4-e2b|gemma4-e4b>
bash scripts/math/evaluate.sh <model> runs/math/<model>/<method>
bash scripts/math/evaluate.sh <model> base
```

For example, S³-OPSD on Qwen3-1.7B:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/math/train.sh s3opsd qwen3-1.7b
CUDA_VISIBLE_DEVICES=0 bash scripts/math/evaluate.sh qwen3-1.7b runs/math/qwen3-1.7b/s3opsd "100 300 500"
```

- **Training.** Every method trains a rank-64 LoRA adapter for 500 steps with 32 rollouts per step
  (non-thinking mode, at most 1,024 new tokens), generated by a vLLM engine colocated on the training
  GPUs. Method settings are in `configs/math/<method>.yaml`; the GPU count, per-device batch, vLLM
  memory share and the S³-OPSD block size of each model are in `configs/math/models/<model>.sh`.
  `train.sh` derives gradient accumulation so that every step covers 32 rollouts. Qwen3-1.7B, 4B and
  8B use one, two and four GPUs. A run resumes from its latest checkpoint.
- **TrOPD** needs teacher rollouts first: `bash scripts/math/generate_tropd_rollouts.sh <model>`.
- **Evaluation.** `evaluate.sh` merges the adapters of steps 100, 300 and 500 (a third argument such as
  `"25 50 75"` selects other steps) and samples 12 solutions per problem in thinking mode with vLLM
  (temperature 1.0, top-p 0.95, up to 38,912 new tokens). Answers are graded with `math-verify`.
- Extra arguments after the model name are passed to the trainer, e.g. `--max_steps 100`. `OUTPUT`,
  `MODEL_PATH` and `MASTER_PORT` override the run directory, the base checkpoint and the port.

---

## Multi-task Learning

```bash
bash scripts/multitask/train.sh <sft|sdpo|sdft|opsd|tip|tropd|s3opsd>
bash scripts/multitask/evaluate.sh <method>
bash scripts/multitask/evaluate.sh base
```

Qwen3-1.7B is fully fine-tuned for 500 steps on the seven-task mixture with 32 prompts per step, and
a checkpoint is saved every 25 steps. `evaluate.sh` evaluates every saved checkpoint (or the
comma-separated steps given as a second argument) on the seven seen and seven unseen benchmarks with
greedy decoding in non-thinking mode, using at most 300 examples per benchmark.

---

## Outputs

```
runs/math/<model>/<method>/              checkpoint-<step>/ (LoRA adapter, every 25 steps), train.log
runs/math/<model>/<method>/merged/       merged checkpoints written by evaluate.sh
results/math/<model>/<method>/step<k>/   aime24.json, aime25.json, hmmt25.json
runs/multitask/<method>/                 checkpoint-<step>/ (full weights, every 25 steps), train.log
results/multitask/<method>/step<k>/      <benchmark>.json, summary.json
```

In the math results, `average_at_n_pct`, `pass_at_n_pct` and `majority_vote_at_n_pct` are Avg@12,
Pass@12 and Maj@12, and every generation is stored with its extracted answer and grade.

---

## Repository Structure

```
configs/
├── accelerate/        1, 2 and 4 GPU launch configs
├── math/              one YAML per method; models/ holds per-model batch and GPU settings
└── multitask/         one YAML per method
s3opsd/                S³-OPSD trainer, importance score and block selection, packing
opd/
├── trainers/          OPSD / SDFT trainer, SDPO, TIP and TrOPD trainers, collator
├── objectives/        divergences, TIP token selection, TrOPD loss
├── data/              training schedule and benchmark preparation, TrOPD rollouts
├── evaluation/        math evaluation and LoRA merging
├── train_distill.py   entry point of the distillation baselines
└── train_grpo.py      GRPO baseline
multitask/             multi-task data, training and evaluation
scripts/               setup, math and multi-task launchers
```

---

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

## Acknowledgements and Licenses

`opd/trainers/opsd_trainer.py` is adapted from [Hugging Face TRL](https://github.com/huggingface/trl)
(Apache-2.0). The mathematical-reasoning training set is the OpenThoughts math subset released with
OPSD, and the baselines follow the official implementations of GRPO, SDPO, SDFT, OPSD, TIP and TrOPD.
Datasets and models keep their own licenses. We thank the authors of the methods and benchmarks we build
on and compare against.
