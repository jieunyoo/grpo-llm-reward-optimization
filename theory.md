## Methodology: Group Relative Policy Optimization (GRPO)

Group Relative Policy Optimization (GRPO) is a reinforcement learning algorithm that improves a language model by generating multiple completions for the same prompt, evaluating their rewards, and updating the model based on their relative performance.

Unlike Proximal Policy Optimization (PPO), GRPO does not require a separately trained value model (critic). Instead, it estimates the relative advantage of each completion using the reward distribution within a group of generated completions.

## How it works

- Input prompts
- Generate 4 completions per ONE prompt
  - num_generations=4
  - max_completion_length=96
  - temperature=0.9
- Calculate an individual reward for each completion, $r_i = -|L_i - 50|$
- Calculate relative advantages within each group of 4 completions
  - $\bar{r} = \frac{1}{G}\sum_{i=1}^{G}r_i$
  - $\sigma_r = \sqrt{\frac{1}{G-1}\sum_{i=1}^{G}(r_i-\bar{r})^2}$
  - $A_i = \frac{r_i - \bar{r}}{\sigma_r + \epsilon}$
- Calculate GRPO loss (loss function used is one created in HF's GRPOTrainer)
  - Simplified loss: $`\mathcal{L}_{\text{GRPO}} \approx -\rho A + \beta D_{\text{KL}}`$
  - $\rho$: Probability ratio between the current and old policies for a generated token.
  - $A$: Relative advantage of the completion within its group.
  - $\beta$: KL regularization coefficient (`beta=0.04`).
  - $D_{\text{KL}}$: KL divergence between the current model and the frozen reference model.
- Perform backpropagation, and accumulate gradients every batch
  - per_device_train_batch_size=4
  - gradient_accumulation_steps=2
  - fp16=True
- Update LoRA weights every 8 completions (effective batch size is 8)
  - per_device_train_batch_size=4
  - gradient_accumulation_steps=2
  - learning_rate=2e-5
  - optim="adamw_torch"
  - max_grad_norm=1.
- Clear accumulated gradients
- Repeat but now with updated LLM

