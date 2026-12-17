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

## Experiment 00: Fault-Tolerant Training and Checkpoint Recovery

### Objective

Validate persistent checkpointing and recovery of GRPO training under transient cloud computing environments.

### Methodology

A controlled interruption experiment was performed using SmolLM2-135M-Instruct with LoRA fine-tuning on an NVIDIA T4 GPU in Google Colab.

| Parameter | Configuration |
|---|---|
| Training examples | 64 |
| Total optimizer steps | 12 |
| Checkpoint interval | 4 steps |
| Deliberate interruption | Step 4 |
| Persistent storage | Google Drive |
| Training framework | Hugging Face TRL |
| Fine-tuning method | LoRA |

Training was deliberately stopped after the fourth optimizer step. The checkpoint was saved to persistent storage, and the entire Colab runtime was subsequently deleted.

A new runtime was initialized independently, dependencies were reinstalled, and training was resumed from the saved checkpoint.

### Results

**Checkpoint recovery test: PASSED**

- Persistent checkpoints survived runtime deletion.
- Training successfully resumed from optimizer step 4.
- Training completed all 12 planned optimizer steps.
- Training history was preserved across runtime sessions.
- The checkpoint recovery workflow was validated before larger-scale experiments.

![Checkpoint recovery training history](results/000_checkpoint_test/checkpoint_recovery.png)

### Engineering significance

This experiment establishes a recoverable training workflow for resource-constrained cloud GPU environments, reducing the risk of lost computational work due to runtime termination.

The workflow supports restoration of model adapters, optimizer state, learning rate scheduler state, and training progress.

### Limitations

The experiment validates functional checkpoint recovery. Numerical equivalence between uninterrupted and resumed training has not yet been established. Recovery from a partially written or corrupted checkpoint was not tested.

### Reproducibility

- [Checkpoint recovery notebook](00_checkpointRecoveryTest.ipynb)
- [Experimental results](results/000_checkpoint_test/)



## Experiment 01: Proof of concept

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
