# From a human comparison to a PPO update

## Train the reward model

For one question, a person prefers answer A over B. The reward model sees both answers with the same question and produces two scalar scores. If it gives A a score of 1.2 and B a score of 0.2, it assigns the preference a probability of `sigmoid(1.2 - 0.2) ≈ 0.73`. The ranking loss is `-log(0.73) ≈ 0.31`. Backpropagation teaches the reward model to increase the gap for that preference.

The public label says which answer was preferred. It does not specify the magnitude of the score. That is why the project measures held-out pair accuracy and validation loss. The validation data is from HH, so that measure reflects performance on HH preferences.

## Collect a rollout

The actor samples a fresh response to a GSM8K training question. Each generated token is an action. For each action, the code keeps the log probability from the rollout policy and the state value from the critic. The value predicts the future shaped reward from the prompt plus the response so far.

The original Qwen3 checkpoint acts as a fixed reference. Disabling the LoRA layers recovers that reference with the same frozen weights. Suppose the rollout policy has log probability −0.40 for a token while the reference assigns −0.60. With `kl_coef = 0.05`, that sampled token gets a shaping reward of `-0.05 × 0.20 = -0.01`. The reward model's response score is added to the final token's reward, so a response with terminal score 1.20 would give the final token a reward of 1.19 if its shaping reward were −0.01.

## Compute the advantages and update

Suppose the two token rewards are `[-0.01, 1.19]` and the critic predicts `[0.20, 0.50]`. With `gamma = 1` and `lambda = 0.95`, the last token's advantage is `1.19 - 0.50 = 0.69`. The first token's advantage is `(-0.01 + 0.50 - 0.20) + 0.95 × 0.69 ≈ 0.946`. This is how the terminal score gives earlier actions training credit. A response that reaches the token cap ends the rollout just like an EOS in this project, with zero bootstrap value at the boundary.

PPO compares the current token probability to the probability saved when that token was sampled. An action going from probability 0.20 to 0.30 has a ratio of 1.50. With a positive advantage and clip range 0.20, the surrogate uses an effective ratio of 1.20 in that case. The critic learns from squared error against the GAE return targets. The KL shaping term compares to the original policy, while PPO's clipping compares to the rollout policy. These refer to different snapshots once training has progressed.

In chapter 6, your GRPO loop compares several responses to the same question to produce advantages. This project uses a learned critic to estimate advantages at token positions. Your chapter also checked final answers to produce rewards, which is RL with verifiable rewards. Here, human choices train the reward model, and that model supplies the PPO reward. The held-out numeric check independently measures math accuracy.

## How to read an experiment

- **Reward validation accuracy** measures how often the reward model ranks the HH preferred answer higher. A tie receives half credit.
- **PPO reward and shaped return** measure what the current policy is optimizing. They are averages over newly sampled training prompts, so individual updates can vary with prompt difficulty.
- **Exact match and parse rate** measure held-out numerical accuracy and adherence to the requested answer format. Read individual responses to check the quality of the reasoning.
- **Response length** helps spot changes in verbosity or responses cut off by the token limit.

This implementation uses sequential rollouts, one response per forward pass, a small Qwen-specific LoRA implementation, and JSONL metrics. The purpose is to make the training algorithm readable and practical on a single GPU.
