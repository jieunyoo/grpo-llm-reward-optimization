# GRPO for Small Language Models

An independent experimental study of Group Relative Policy Optimization (GRPO) for small language models under resource-constrained GPU environments.

## Research objectives

- Investigate reinforcement learning and reward optimization.
- Evaluate parameter-efficient fine-tuning using LoRA.
- Study training stability and generalization.
- Investigate reward hacking and unintended behavioral changes.
- Assess computational efficiency on accessible hardware.

## Experimental setup

| Component | Configuration |
|---|---|
| Base model | SmolLM2-135M-Instruct |
| Dataset | mlabonne/smoltldr |
| Training algorithm | GRPO |
| Fine-tuning method | LoRA |
| Hardware | NVIDIA T4 (16 GB) |
| Platform | Google Colab |
| LoRA rank | 16 |
| Learning rate | 2e-5 |
| Generations per prompt | 4 |
| KL penalty coefficient | 0.04 |
| Target completion length | 50 tokens |

## Reward function

The initial experiment uses a deterministic token-length reward:

`R = -abs(50 - completion_length)`

The maximum reward is zero, corresponding to a generated response containing exactly 50 tokens.

## Experiment 001: Proof of concept

The initial experiment uses 100 training examples and one training epoch to establish a working GRPO training and evaluation pipeline.

Completed milestones:

- T4-compatible training environment
- GRPO training with LoRA
- Token-level reward calculation
- Held-out evaluation
- Model serialization and LoRA merging
- Inference using the Transformers pipeline

## Experiment roadmap

| Experiment | Description | Status |
|---|---|---|
| 001 | Proof of concept, 100 samples only | Completed |


## Reproducibility

Training notebooks, experimental configurations, and evaluation metrics are maintained in this repository.

Model weights and training checkpoints are stored separately.

## Acknowledgments

The initial implementation is adapted from the Hugging Face LLM Reasoning Course GRPO practical exercise by Maxime Labonne.

12/17/26: Modifications include NVIDIA T4 compatibility, token-level reward calculation, held-out evaluation, model serialization, and experimental result tracking.

## Project status

Independent research project. Results are preliminary.
