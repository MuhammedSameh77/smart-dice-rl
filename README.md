# Smart Dice Board Game - Reinforcement Learning (Project 2)

## Files
| File | Purpose |
|---|---|
| `smart_dice_env.py` | Gymnasium environment (`SmartDiceEnv`), random board generator, **BFS optimum**, evaluation helpers |
| `tabular_agents.py` | **Q-Learning** and **SARSA** with epsilon-greedy exploration |
| `sb3_agents.py` | **DQN, PPO, A2C** (Stable-Baselines3) + episode logger callback |
| `experiments.py` | Runs 3 board configs x 5 algorithms, saves tables + all plots |
| `results/` | Tables (`results_table.csv`) and figures from the tabular run already executed |

## Run
```bash
pip install -r requirements.txt
python experiments.py                              # all 5 algorithms (tabular + SB3)  ~10-20 min on CPU
python experiments.py --algos qlearning sarsa      # tabular only (no PyTorch needed)
python experiments.py --quick                      # 10% budget smoke test
```
On Google Colab: upload the folder, `!pip install gymnasium stable-baselines3`, then `!python experiments.py`.

## Design decisions (state these in the report)
* State = square (Discrete N), action = dice value 1..6 (Discrete 6).
* Invalid move (target > N): agent stays, reward -10, the move still counts.
* Rewards: goal +100, ladder +20, normal -1, snake -20, invalid -10 (as in the brief).
* Episode limit = max(20, 4 x BFS-optimal rolls); reaching the goal in time = success.
* Convergence criterion: first episode where the rolling-100 success rate >= 90% AND rolling-100
  mean episode length <= 1.5 x BFS optimum (training metrics, exploration included).
* Evaluation: greedy policy on a *separate* environment instance (100 games), plus a noisy
  evaluation with 10% random dice choices (200 games) as a robustness check.
  The core board is deterministic, so greedy games are identical; the noisy run adds variety.
* Why these 3 deep algorithms: DQN (value-based, off-policy, replay buffer - deep version of
  Q-Learning), PPO (policy-gradient, on-policy, clipped objective - stable), A2C (actor-critic,
  on-policy, simpler/faster than PPO). They cover the three main families.
* `exp3b_N100_ladder0` = same board as exp3 with the ladder bonus set to 0 (see "Finding" below).

## Results already produced (tabular, seed 0, board seed 2)
| Config | BFS opt. | Q-Learning (moves / success) | SARSA (moves / success) | Random policy success |
|---|---|---|---|---|
| N=30, 3S/3L | 4 | 4.0 / 100% | 4.0 / 100% | 82% |
| N=50, 5S/5L | 5 | 5.0 / 100% | 5.0 / 100% | 43% |
| N=100, 8S/8L (prescribed rewards) | 9 | 36.0 / **0%** (loops) | 10.0 / 100% | 27% |
| N=100, ladder bonus = 0 | 9 | 9.0 / 100% | 11.0 / 100% | 32% |

DQN / PPO / A2C numbers: run `python experiments.py` (SB3 could not be installed in my sandbox,
so those parts are written but not executed - check the output once and tune the
hyper-parameters in `sb3_agents.py` if needed).

## Finding worth putting in the report: reward hacking
With the prescribed rewards, the N=100 board contains a loop
`23 -> ... -> 28 (ladder +20) -> 34 -> ... -> 47 (ladder +20) -> 58 ... -> 80 (snake -20) -> 23`
worth about +14 per lap. A greedy Q-Learning agent learns to circle forever instead of finishing.
Removing the ladder bonus makes every cycle negative and learning becomes optimal again. This
answers the "how does the reward function affect the policy" question and covers Challenge 6.
Results depend on the seed - re-run with `--seed 1,2,...` and report the average if you want rigor.
