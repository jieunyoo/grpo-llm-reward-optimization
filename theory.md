## Methodology: Group Relative Policy Optimization (GRPO)

Group Relative Policy Optimization (GRPO) is a reinforcement learning algorithm that improves a language model by generating multiple completions for the same prompt, evaluating their rewards, and updating the model based on their relative performance.

Unlike Proximal Policy Optimization (PPO), GRPO does not require a separately trained value model (critic). Instead, it estimates the relative advantage of each completion using the reward distribution within a group of generated completions.

### 1. Reward Function

The objective of this experiment is to encourage the language model to generate summaries containing approximately 50 tokens.

For a generated completion $o_i$, let $L_i$ denote its token length, excluding special tokens, and let $L_{\text{target}} = 50$.

The reward is defined as the negative absolute error:

$$
r_i = -|L_i - L_{\text{target}}|
$$

The maximum possible reward is zero, corresponding to a completion containing exactly 50 tokens. Both shorter and longer completions are penalized.

| Generated tokens | Absolute error | Reward |
|---:|---:|---:|
| 20 | 30 | -30 |
| 40 | 10 | -10 |
| 48 | 2 | -2 |
| 50 | 0 | 0 |
| 55 | 5 | -5 |
| 80 | 30 | -30 |

This reward function provides a simple, interpretable objective for investigating reinforcement learning behavior. However, it does not explicitly reward factual accuracy, coherence, or summarization quality.

### 2. Group Generation

For each input prompt $q$, the current policy generates a group of $G$ completions:

$$
\{o_1,o_2,\ldots,o_G\}
\sim \pi_{\theta_{\text{old}}}(\cdot|q)
$$

In this experiment, $G=4$.

Each completion is evaluated independently using the reward function, producing a group of rewards:

$$
\{r_1,r_2,\ldots,r_G\}
$$

Generating multiple completions allows the algorithm to compare different responses to the same prompt rather than evaluating each response in isolation.

### 3. Relative Advantage

The mean reward within a group is calculated as:

$$
\bar{r}=\frac{1}{G}\sum_{i=1}^{G}r_i
$$

The group reward standard deviation is:

$$
\sigma_r=
\sqrt{\frac{1}{G-1}
\sum_{i=1}^{G}(r_i-\bar{r})^2}
$$

The normalized relative advantage of completion $i$ is then:

$$
A_i=\frac{r_i-\bar{r}}{\sigma_r+\epsilon}
$$

where $\epsilon$ is a small numerical constant that prevents division by zero.

The advantage measures how well a completion performs relative to the other completions generated for the same prompt.

- $A_i>0$: The completion performs better than the group average.
- $A_i<0$: The completion performs worse than the group average.
- $A_i=0$: The completion performs at the group average.

The advantage is dimensionless because the reward difference is normalized by the reward standard deviation.

Importantly, a completion can have a negative absolute reward but a positive relative advantage. This means that the completion is not perfect, but it is better than the other generated responses.

### 4. GRPO Optimization Objective

GRPO updates the language model by increasing the probability of generating completions with positive relative advantages and decreasing the probability of generating completions with negative relative advantages.

For generated token $o_{i,t}$, the policy probability ratio is:

$$
\rho_{i,t}(\theta)=
\frac{
\pi_\theta(o_{i,t}|q,o_{i,<t})
}{
\pi_{\theta_{\text{old}}}(o_{i,t}|q,o_{i,<t})
}
$$

Here, $\pi_\theta$ represents the updated policy and $\pi_{\theta_{\text{old}}}$ represents the policy used to generate the training completions.

A simplified representation of the GRPO objective is:

$$
\mathcal{J}_{\text{GRPO}}(\theta)
=
\mathbb{E}\left[
\frac{1}{G}
\sum_{i=1}^{G}
\frac{1}{T_i}
\sum_{t=1}^{T_i}
\left(
\min\left[
\rho_{i,t}A_i,
\operatorname{clip}(\rho_{i,t},1-\delta,1+\delta)A_i
\right]
-\beta D_{\text{KL},i,t}
\right)
\right]
$$

where:

- $G$ is the number of generated completions per prompt.
- $T_i$ is the number of generated tokens in completion $i$.
- $A_i$ is the normalized relative advantage.
- $\rho_{i,t}$ is the policy probability ratio.
- $\delta$ is the policy clipping parameter.
- $\beta$ controls the strength of KL regularization.
- $D_{\text{KL},i,t}$ represents the token-level KL penalty relative to the reference model.

The clipping mechanism limits the incentive for excessively large policy updates, while KL regularization discourages the trained model from deviating excessively from the reference model.

The training loss is obtained by minimizing the negative optimization objective:

$$
\mathcal{L}_{\text{GRPO}}(\theta)
=
-\mathcal{J}_{\text{GRPO}}(\theta)
$$

The exact loss normalization depends on the GRPO implementation and configuration. This experiment uses the Hugging Face TRL implementation.

### 5. KL Divergence Regularization

Kullback–Leibler (KL) divergence measures the difference between two probability distributions.

For the trained policy $\pi_\theta$ and reference policy $\pi_{\text{ref}}$, KL divergence can be expressed as:

$$
D_{\text{KL}}(\pi_\theta\|\pi_{\text{ref}})
=
\sum_x
\pi_\theta(x)
\log
\frac{\pi_\theta(x)}{\pi_{\text{ref}}(x)}
$$

In language model training, these distributions describe probabilities over possible next tokens, conditioned on the preceding context.

The KL penalty discourages excessive deviation from the original model while allowing the policy to improve its reward.

This experiment uses:

$$
\beta=0.04
$$

A larger value of $\beta$ generally encourages the trained model to remain closer to the reference model, while a smaller value allows greater flexibility in reward optimization.

### 6. Evaluation Metrics

The trained model is evaluated on held-out prompts that were not used during training.

#### Mean Completion Length

For $N$ evaluation examples:

$$
\bar{L}=\frac{1}{N}\sum_{i=1}^{N}L_i
$$

This measures the average number of generated tokens.

#### Mean Absolute Error (MAE)

The mean absolute error measures the average deviation from the target completion length:

$$
\text{MAE}
=
\frac{1}{N}
\sum_{i=1}^{N}
|L_i-L_{\text{target}}|
$$

Lower MAE indicates better adherence to the target length.

Unlike mean completion length, MAE prevents errors from shorter and longer completions from canceling each other.

#### Mean Reward

The mean reward is:

$$
\bar{r}=\frac{1}{N}\sum_{i=1}^{N}r_i
$$

Given the reward definition used in this experiment:

$$
\boxed{\bar{r}=-\text{MAE}}
$$

Therefore, maximizing the mean reward is equivalent to minimizing the mean absolute length error.

#### Target-Length Accuracy

The percentage of completions within five tokens of the target is:

$$
P_{\pm5}
=
\frac{100}{N}
\sum_{i=1}^{N}
\mathbf{1}(|L_i-50|\leq5)
$$

where $\mathbf{1}$ is an indicator function that equals one when the condition is satisfied and zero otherwise.

This measures the percentage of generated completions containing between 45 and 55 tokens.

#### Paired Reward Improvement

For each held-out prompt, the reward improvement relative to the original pretrained model is:

$$
\Delta r_i
=
r_i^{\text{GRPO}}
-
r_i^{\text{original}}
$$

The mean paired reward improvement is:

$$
\overline{\Delta r}
=
\frac{1}{N}
\sum_{i=1}^{N}\Delta r_i
$$

Positive values indicate improved adherence to the target completion length.

This paired comparison also allows us to investigate whether improvements are consistent across individual prompts.

#### Repeated Trigram Fraction

To investigate potential reward hacking, the fraction of repeated word trigrams is calculated as:

$$
R_3
=
1-\frac{N_{\text{unique trigrams}}}
{N_{\text{total trigrams}}}
$$

A value of zero indicates that no word trigrams are repeated.

This metric provides a preliminary diagnostic of repetitive generation, but it does not directly measure semantic quality or factual accuracy.
