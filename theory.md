## Algorithm: Group Relative Policy Optimization (GRPO)

Group Relative Policy Optimization (GRPO) is a reinforcement learning algorithm that improves a language model by generating multiple completions for the same prompt, evaluating their rewards, and updating the model based on their relative performance.

Unlike Proximal Policy Optimization (PPO), GRPO does not require a separately trained value model (critic). Instead, it estimates the relative advantage of each completion using the reward distribution within a group of generated completions.

## Training Steps

### 1. Model Preparation: LoRA

- Instead of directly updating the original weight matrix $W_0$, LoRA introduces two smaller trainable matrices, $A$ and $B$.
  - $W_{\text{effective}} = W_0 + \frac{\alpha}{r}BA$
  - `r=16`: Rank of the low-rank matrices.
  - `lora_alpha=32`: LoRA scaling parameter.
  - $\frac{\alpha}{r}=\frac{32}{16}=2$
  - Therefore, $W_{\text{effective}}=W_0+2BA$
- Freeze the original pretrained weights $W_0$.
- Initialize the trainable LoRA adapters.
  - `target_modules="all-linear"`
  - `lora_dropout=0.0`
  - `bias="none"`

### 2. GRPO Training Loop

- Input prompts.
  - Training dataset: 1,000 prompts (50% of the full training dataset).
  - `max_prompt_length=512`

- Generate 4 completions per prompt.
  - `num_generations=4`
  - `max_completion_length=96`
  - `temperature=0.9`

- Calculate an individual reward for each completion.
  - $r_i=-|L_i-50|$
  - $r_i$: Reward assigned to completion $i$.
  - $L_i$: Number of generated tokens in completion $i$, excluding special tokens.
  - Target completion length: 50 tokens.

- Calculate relative advantages within each group of 4 completions.
  - Group mean reward:
    - $\bar{r}=\frac{1}{G}\sum_{i=1}^{G}r_i$
  - Group reward standard deviation:
    - $\sigma_r=\sqrt{\frac{1}{G-1}\sum_{i=1}^{G}(r_i-\bar{r})^2}$
  - Relative advantage:
    - $A_i=\frac{r_i-\bar{r}}{\sigma_r+\epsilon}$
  - $G=4$: Number of completions per prompt.
  - $\epsilon$: Small constant to prevent division by zero.
  - Positive advantage reinforces relatively better-performing completions; Negative advantage discourages relatively worse-performing completions.

- Calculate GRPO loss (implemented internally by Hugging Face's `GRPOTrainer`).
  - Simplified loss: $`\mathcal{L}_{\text{GRPO}} \approx -\rho A + \beta D_{\text{KL}}`$
  - $\rho$: Ratio of the probability assigned to a generated token by the current policy to that assigned by the old policy (the model used to generate the completion).
    - A policy is the probability distribution that determines which action the model takes. 
  - $A$: Relative advantage of the completion within its group.
  - $\beta$: KL regularization coefficient (`beta=0.04`).
  - $D_{\text{KL}}$: KL divergence between the current model and the frozen reference model.
  - The policy optimization term encourages higher-reward behavior.
  - The KL penalty discourages excessive deviation from the original model
  - Loss normalization algo: BNPO: Batch-level Normalized Policy Optimization.
    - `loss_type="bnpo"`  
    - Normalize the total loss by the total number of active tokens in the local batch.
    - Unlike conventional GRPO, BNPO gives equal weight to individual active tokens rather than equal aggregate weight to each completion. So, longer completions have more token-level loss contributions.
  - Calculate gradients of the GRPO loss with respect to the LoRA matrices $A$ and $B$.
  - The original pretrained weights $W_0$ remain frozen.
  - `per_device_train_batch_size=4`
  - `fp16=True`
  - Available option: policy clipping
    - `epsilon=0.2` with clipping interval: $[0.8,1.2]$
    - Limits the optimization incentive for excessively large policy changes.
    - This option is not used though right now because fresh completions are generated using the current policy rather than reusing previously generated completions
- Accumulate gradients from two batches.
  - `gradient_accumulation_steps=2`
  - Effective batch size: $4\times2=8$ completions.
  - Effective gradient: $g_{\text{effective}}=\frac{g_1+g_2}{2}$
  - No optimizer weight update occurs until both batches have been processed.

- Update LoRA weights every 8 completions.
  - `learning_rate=2e-5`
  - `optim="adamw_torch"`
  - `max_grad_norm=1.0`
  - Apply gradient clipping before the optimizer update.
  - AdamW updates the adapter matrices $A$ and $B$ using the accumulated gradients.
  - Immediately after each optimizer update, the effective weight matrix changes:
    - $W_{\text{effective}}=W_0+2BA$
  - The updated adapter modifies the model's next-token probability distributions.
  - The original weights and LoRA adapters remain stored separately throughout training.

- Clear accumulated gradients.

- Repeat using the updated language model.
  - `num_train_epochs=1`
  - Total training prompts: 1,000.
  - Total generated completions: $1000\times4=4000$
  - Total optimizer updates: $\frac{4000}{8}=500$

### 3. Post-Training

- Save the trained LoRA adapter separately.
- Evaluate the original model with LoRA adapters disabled.
- Evaluate the trained model with LoRA adapters enabled.
- Compare original and trained model performance using held-out evaluation prompts.
- After all 500 optimizer updates and evaluation, merge the final LoRA adapter into the original pretrained weights.
  - $W_{\text{merged}}=W_0+2B_{\text{final}}A_{\text{final}}$
  - `merged_model = eval_model.merge_and_unload()`
- Save the merged model for standalone inference.
- No separate LoRA adapter is required when using the merged model.
- Adapter merging is not an additional training step; it combines the learned adapter weights with the original pretrained weights.

## Libraries and Their Roles

| Library / Component | Responsibility in Our Experiment |
|---|---|
| Transformers | Load the pretrained LLM, tokenize inputs, and generate completions. |
| PEFT (from HF) | Create, attach, manage, save, disable, and merge LoRA adapters. |
| TRL (`GRPOTrainer`) from HF | Calculate relative advantages and GRPO loss, and manage the training loop. |
| PyTorch | Perform forward passes, backpropagation, and gradient calculations. |
| AdamW (`torch.optim.AdamW`) | Update the trainable LoRA parameters using the calculated gradients. |
| Accelerate | Manage device placement, mixed-precision training, and gradient accumulation. |

## Training Methodology and Implementation

| Component | Implementation |
|---|---|
| Reinforcement learning algorithm | Group Relative Policy Optimization (GRPO) |
| Training framework | Hugging Face TRL (`GRPOTrainer`) |
| Reward function | Negative absolute deviation from 50 tokens |
| Relative advantage | Group-based reward standardization (`scale_rewards=True`) |
| Loss normalization | BNPO (`loss_type="bnpo"`) |
| Policy clipping | `epsilon=0.2` (effectively inactive with `num_iterations=1`) |
| KL regularization | `beta=0.04` |
| Reference policy | Frozen original pretrained model |
| Fine-tuning method | LoRA (`r=16`, `lora_alpha=32`) |
| Optimizer | AdamW |
| Learning rate | `2e-5` |
| Gradient clipping | `max_grad_norm=1.0` |
| Gradient accumulation | 2 batches per optimizer update |
| Numerical precision | FP16 mixed-precision training |
| Model serialization | Separate LoRA adapter and merged standalone model |
