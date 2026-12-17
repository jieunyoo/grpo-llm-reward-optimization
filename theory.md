## Methodology: Group Relative Policy Optimization (GRPO)

Group Relative Policy Optimization (GRPO) is a reinforcement learning algorithm that improves a language model by generating multiple completions for the same prompt, evaluating their rewards, and updating the model based on their relative performance.

Unlike Proximal Policy Optimization (PPO), GRPO does not require a separately trained value model (critic). Instead, it estimates the relative advantage of each completion using the reward distribution within a group of generated completions.

