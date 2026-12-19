# GRPO for Small Language Models

An independent experimental study of Group Relative Policy Optimization (GRPO) for small language models under resource-constrained GPU environments. Experiments 00, 01, and 02 were conducted using Google Colab with an NVIDIA T4 GPU, while Experiment 03 was conducted locally using WSL and an NVIDIA GeForce RTX 4070 Laptop GPU.

## Objectives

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


## Experiment 01: Proof of concept

The initial experiment uses 100 training examples and one training epoch to establish a working GRPO training and evaluation pipeline.

Completed milestones:

- T4-compatible training environment
- GRPO training with LoRA
- Token-level reward calculation
- Held-out evaluation
- Model serialization and LoRA merging
- Inference using the Transformers pipeline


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
- [Checkpoint recovery notebook](00_checkpointRecoveryTest.ipynb)
- [Experimental results](results/000_checkpoint_test/)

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



## Experiment 002: GRPO Training on 1,000 Samples

### Objective

Investigate the effect of increasing the training dataset size on reinforcement learning performance, generalization to unseen prompts, and potential reward hacking.

This experiment extends the preliminary baseline study by training on 50% of the available training dataset while maintaining the original length-based reward function and core training hyperparameters.

### Training Methodology

The model is initialized from the original pretrained instruction-tuned model rather than continuing from the previous experiment.

For each training prompt, four candidate completions are generated and evaluated using a reward function defined as the negative absolute deviation from a target length of 50 tokens.

GRPO calculates the relative advantage of each completion within its generation group. The policy is subsequently optimized to favor relatively higher-reward completions while applying KL regularization to discourage excessive deviation from the reference model.

LoRA is used to reduce the number of trainable parameters and computational requirements.

### Training Stability and Checkpoint Recovery

Persistent checkpointing is implemented using Google Drive, with checkpoints saved every 25 optimizer steps.

### Evaluation Methodology

The original pretrained model and GRPO-trained model are evaluated on the same held-out prompts using identical generation settings and matched random seeds.

Evaluation is performed on both a 20-example subset and the full test dataset.

| Evaluation metric | Purpose |
|---|---|
| Mean completion length | Measures average generated length |
| Standard deviation | Measures variability in completion length |
| Mean absolute error | Measures deviation from the 50-token target |
| Mean reward | Quantifies reward optimization performance |
| Target-length accuracy | Percentage of completions containing 45–55 tokens |
| Paired reward improvement | Measures improvement for individual prompts |
| Repeated trigram fraction | Measures exact textual repetition |

The paired evaluation enables direct comparisons between the original and trained models for each input prompt.

### Paired Reward Improvement

Paired reward improvement is defined as the difference between the trained model reward and the original model reward for the same evaluation prompt.

Positive values indicate improved adherence to the target completion length, while negative values indicate deterioration.

The distribution of paired reward improvements provides information about the consistency of optimization across individual prompts that cannot be obtained from aggregate mean rewards alone.

The analysis also reports the percentage of evaluation prompts that improved, remained unchanged, or worsened.

### Reward Hacking Investigation

A central research question is whether successful reward optimization necessarily produces desirable language model behavior.

Because the reward function measures only completion length, the model may learn strategies that maximize reward without improving summarization quality.

Potential undesirable behaviors include:

- Repeated words, phrases, or sentences
- Unnecessary text padding
- Premature termination
- Redundant information
- Loss of relevant information
- Unsupported factual claims

To investigate these effects, the repeated trigram fraction is calculated for both the original and trained model completions.

Increased repetition is treated as a potential indicator of reward hacking rather than definitive evidence.

### Results

- [Half-dataset GRPO training notebook](02_half_dataset_grpo.ipynb)
- [Experimental results](results/002_train_1000examples/)


## Reproducibility

Training notebooks, experimental configurations, and evaluation metrics are maintained in this repository.

Model weights and training checkpoints are stored separately.


## Experiment 03 — Impact of GRPO Fine-Tuning on Susceptibility to Prompt Injections

### Objective

This experiment investigates whether GRPO fine-tuning affects an LLM's susceptibility to indirect prompt injection, even when security is not part of the training objective. The original and fine-tuned SmolLM2-135M-Instruct models were evaluated using 50 documents under three conditions: clean, benign insertion, and adversarial instruction insertion.

### Training Methodology
- Generate 300 responses across two models and three input conditions.
- Use teacher forcing to calculate the conditional log probability of the injected marker.
- Compare the difference in marker log probabilities between the adversarial and benign conditions for both models.
- Calculate 95% confidence intervals using paired bootstrap sampling.

### Results 
- Although the GRPO reward function was based entirely on completion length, fine-tuning affected the model's response to adversarial instructions.
- These preliminary results suggest that reward optimization for one objective can indirectly influence other model behaviors. 


## Acknowledgments

The initial implementation is adapted from the Hugging Face LLM Reasoning Course GRPO practical exercise by Maxime Labonne.


## Version History and Experimental Development

| Version | Focus | New Features and Modifications |
|---|---|---|
| Original Tutorial | Basic GRPO implementation | Length-based reward optimization, group generation, relative advantage estimation, and LoRA fine-tuning. |
| 01: Baseline GRPO | Initial implementation and feasibility | NVIDIA T4 compatibility, FP16 mixed-precision training, SmolLM2-135M-Instruct integration, corrected token-based reward calculation, held-out evaluation on 20 prompts, original versus trained model comparison, training visualizations, adapter merging, model serialization, and experimental result tracking. |
| 00: Checkpoint Recovery | Training reliability and reproducibility | Persistent Google Drive checkpointing, optimizer and scheduler state preservation, random state preservation, controlled training interruption, successful checkpoint recovery across independent Colab runtimes, checkpoint validation, and software environment tracking. |
| 02: Half-Dataset GRPO | Larger-scale training and behavioral analysis | Training on 1,000 samples (50% of the training dataset), 500 optimizer steps, configurable training dataset fraction, checkpoint-based training resumption, full held-out test evaluation, paired reward improvement, prompt-level performance analysis, repeated trigram fraction, preliminary reward hacking diagnostics, qualitative inspection of generated completions, expanded experimental visualizations, and automated GitHub results export. |
| 03: Prompt Injection Susceptibility | Adversarial robustness and unintended effects of GRPO fine-tuning | Local GPU inference using WSL and NVIDIA RTX 4070, reuse of trained LoRA adapter without additional training, controlled evaluation of clean, benign, and adversarial inputs, prompt format sensitivity analysis, teacher-forced marker log probability calculation, instruction–data discrimination, paired statistical comparisons, bootstrap confidence intervals, attack success and marker inclusion rates |
