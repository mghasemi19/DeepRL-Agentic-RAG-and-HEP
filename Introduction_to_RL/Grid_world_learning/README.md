# Reinforcement Learning with GridWorld

This project teaches reinforcement learning through a small, deterministic GridWorld. The notebooks use the same environment to show how to evaluate a policy, improve it using known transitions, and learn a policy from sampled experience. A policy tells the agent which action to take. A value estimates the discounted reward the agent can expect in the future.

The board has three rows, four columns, and one wall. The agent starts at `(2, 0)` in zero-based `(row, column)` coordinates. Entering either terminal ends the episode and pays +1 or −1. Some demos use a step cost to make longer routes less rewarding.

## Run the notebooks

Start Jupyter from this project folder so the algorithm notebooks can import `gridWorldGame.py`. If you need JupyterLab and the notebook dependencies, run:

```powershell
python -m pip install jupyterlab numpy matplotlib
python -m jupyterlab
```

Open [gridWorldGame.ipynb](gridWorldGame.ipynb), select a Python kernel, and choose **Run All**. It walks through the environment and shows how to plot legal moves, rewards, episode routes, cumulative rewards, and state values with Matplotlib. Try changing `step_cost` or `gamma` and rerunning the related cells.

## Project files

| File | What it covers |
| --- | --- |
| [README.md](README.md) | Original tutorial with RL concepts, diagrams, references, and links to further reading. |
| [gridWorldGame.py](gridWorldGame.py) | Shared environment with the `Grid` class, standard and step-cost boards, and text helpers for printing values and policies. |
| [gridWorldGame.ipynb](gridWorldGame.ipynb) | Runnable walkthrough of the environment code with movement examples and Matplotlib visualizations. |
| [policy_iteration_demo.ipynb](policy_iteration_demo.ipynb) | Alternates between evaluating the current policy and improving it. |
| [value_iteration_demo.ipynb](value_iteration_demo.ipynb) | Updates each state value using the best available action, then extracts a greedy policy. |
| [monte_carlo_demo.ipynb](monte_carlo_demo.ipynb) | Estimates the value of a fixed policy by averaging first-visit returns from completed episodes. |
| [monte_carlo_es_demo.ipynb](monte_carlo_es_demo.ipynb) | Learns a policy from episodes that begin with a randomly selected state and action. |
| [monte_carlo_epsilon_greedy_demo.ipynb](monte_carlo_epsilon_greedy_demo.ipynb) | Learns a policy from completed episodes while taking occasional random actions. |
| [td_prediction.ipynb](td_prediction.ipynb) | Uses TD(0) to evaluate a policy by updating state values from one-step transitions. |
| [SARSA_demo.ipynb](SARSA_demo.ipynb) | Implements on-policy TD control using the next action the agent actually selects. |
| [q_learning_demo.ipynb](q_learning_demo.ipynb) | Implements off-policy TD control using the highest estimated action value in the next state. |
| [func_approx_q_learning_demo.ipynb](func_approx_q_learning_demo.ipynb) | Uses a linear model with state-action features to approximate Q-values. |

## Suggested study order

1. **Environment.** Run the GridWorld walkthrough and follow one episode from start to finish.
2. **Planning.** Compare policy iteration and value iteration using the known grid dynamics.
3. **Learning from experience.** Compare Monte Carlo prediction with TD(0), then use the two Monte Carlo control notebooks to see how exploration changes the policy.
4. **Action values.** Compare SARSA and tabular Q-learning, then move on to Q-learning with function approximation.
