# Smart Dice Board Game – Reinforcement Learning (Project 2)

A snakes-and-ladders style board game where the **agent chooses the dice value** (1–6) on every turn.
The goal is to reach the last square in as few moves as possible. The project builds a Gymnasium environment,
trains **five RL algorithms** on it – **Q-Learning, SARSA** (tabular) and **DQN, PPO, A2C** (deep, Stable-Baselines3) –
and compares them with the **exact optimum found by breadth-first search (BFS)** on three board sizes (30, 50, 100 squares).

> **Headline finding – reward hacking.** With the prescribed rewards (ladder = +20, normal move = −1) the 100-square board
> contains loops that pay a *positive* reward per lap. Q-Learning, DQN and PPO learn to circle forever instead of finishing
> (0 % success). Setting the ladder bonus to 0 fixes every algorithm. See [Key findings](#key-findings).

---

## 1. Project structure

```
smart_dice_rl/
├── Models/                                   <- all code, as Jupyter notebooks (run them in this order)
│   ├── 01_Environment_and_Preprocessing.ipynb
│   ├── 02_Tabular_QLearning_SARSA.ipynb
│   ├── 03_Deep_RL_DQN_PPO_A2C.ipynb
│   └── 04_Results_Comparison_and_Analysis.ipynb
├── Cleaned Data/                             <- validated / processed data produced by the notebooks
│   ├── boards.json                           (+ board_jumps.csv, board_summary.csv)
│   ├── stochastic_random_dice.csv
│   ├── results_tabular.csv, results_tabular_multiseed.csv, results_deep.csv, policies_deep.csv
│   ├── results_table.csv                     <- final merged comparison (all algorithms, all boards)
│   └── training_histories/                   <- per-episode reward / moves / success for every run
├── results/                                  <- figures (PNG) + resumable cache of the deep-RL runs
├── REPORT_NOTES.md                           <- draft answers to the report questions
├── requirements.txt
└── README.md
```

The original Python modules were converted to notebooks:

| Old file | Now lives in |
|---|---|
| `smart_dice_env.py` (environment, BFS, board generator, evaluation) | notebook **01** (repeated in 02/03/04 so each notebook runs stand-alone) |
| `tabular_agents.py` (Q-Learning, SARSA) | notebook **02** |
| `sb3_agents.py` (DQN, PPO, A2C) | notebook **03** |
| `experiments.py` (experiment loop, plots, tables) | split across notebooks **02**, **03** and **04** |

---

## 2. Quick start

```bash
pip install -r requirements.txt          # notebook 03 needs stable-baselines3 + torch; 01, 02, 04 do not
cd Models
jupyter notebook                         # then run the notebooks 01 -> 02 -> 03 -> 04 ("Run All")
```

* Run the notebooks **in order** – each one reads files written by the previous ones.
* They work from the `Models/` folder (local) or from the project root (e.g. **Google Colab**: upload the whole folder,
  `!pip install gymnasium stable-baselines3`, open a notebook, Run All).
* All outputs are already stored inside the notebooks, so you can read them without running anything.

| Notebook | Needs | Typical runtime (1 CPU core) |
|---|---|---|
| 01 Environment & Preprocessing | gymnasium | ~5 s |
| 02 Tabular Q-Learning / SARSA | gymnasium | ~1.5 min (incl. 5-seed robustness study) |
| 03 Deep RL (DQN, PPO, A2C) | + torch, stable-baselines3 | **~20 min** from scratch; seconds when the cache in `results/deep_run_cache/` is used |
| 04 Results & Analysis | – | seconds |

Notebook 03 has two switches in its *Settings* cell: `QUICK = True` (10 % budget, smoke test, nothing written to *Cleaned Data*)
and `FORCE_RETRAIN = True` (ignore the cache).

---

## 3. What each notebook does

### 01 · Environment & Preprocessing  → creates the *Cleaned Data*
1. Defines `SmartDiceEnv` (Gymnasium), the **BFS optimum** and the random-board generator.
2. **Unit-tests the game rules** (ladder, snake, normal square, overshoot, goal).
3. Generates the four board configurations (below).
4. **Validates every board** (8 checks: endpoints inside 2..N−1, all distinct, ladders go up, snakes go down, jump length ≥ 3, goal reachable, BFS path consistent). An invalid board stops the notebook.
5. **Reward audit:** Bellman–Ford search for *positive-reward cycles* that an agent could exploit.
6. Writes the tidy tables, the random-dice baseline and an overview figure.

### 02 · Tabular Q-Learning vs SARSA
Trains both algorithms (α = 0.2, γ = 0.99, ε 1.0 → 0.05 over 60 % of the episodes) on all boards; evaluates greedy and noisy policies;
plots learning curves and the routes taken; compares the learned dice sequence with BFS; **traces the reward loop** the agent gets stuck in;
and repeats the whole study with **5 different agent seeds**.

### 03 · Deep RL: DQN, PPO, A2C
Stable-Baselines3 agents with a 2×64 MLP (the discrete square is one-hot encoded automatically). Same evaluation protocol as notebook 02.
Every run is cached, and the greedy action for every square is exported (`policies_deep.csv`).

### 04 · Results comparison & analysis
Merges everything into `results_table.csv`, adds two diagnostics (**moves until convergence**, **stability over the last 500 training episodes**),
draws the final plots, analyses reward hacking and answers the ten report questions.

---

## 4. Experimental setup

| Config | N | Snakes | Ladders | Rewards | BFS optimum | Episode limit | Tabular episodes | Deep steps |
|---|---|---|---|---|---|---|---|---|
| `exp1_N30` | 30 | 3 | 3 | prescribed | 4 rolls | 20 | 2 000 | 30 000 |
| `exp2_N50` | 50 | 5 | 5 | prescribed | 5 rolls | 20 | 5 000 | 80 000 |
| `exp3_N100` | 100 | 8 | 8 | prescribed | 9 rolls | 36 | 15 000 | 250 000 |
| `exp3b_N100_ladder0` | 100 | 8 | 8 | **ladder = 0** (ablation) | 9 rolls | 36 | 15 000 | 250 000 |

`exp3b` is the **same board** as `exp3`; only the ladder reward differs. All boards use board seed 2, agent seed 0 (plus seeds 0–4 for the tabular robustness study).

### Design decisions
| Topic | Decision |
|---|---|
| State | current square, `Discrete(N)` |
| Action | dice value 1–6, `Discrete(6)` (the agent *chooses* the dice – deterministic core game) |
| Invalid move | target > N: the agent **stays**, reward −10, the move still counts |
| Rewards | goal **+100**, ladder **+20**, normal **−1**, snake **−20**, invalid **−10** |
| Jumps | applied immediately after landing; no chaining (all jump endpoints are distinct) |
| Episode limit | `max(20, 4 × BFS optimum)` moves; reaching the goal inside the limit = success |
| Convergence | first episode where rolling-100 success ≥ 90 % **and** rolling-100 mean length ≤ 1.5 × BFS optimum (training games, exploration included) |
| Evaluation | greedy policy on a **separate** environment (100 games) + noisy policy with 10 % random dice (200 games) |
| Why these deep algorithms | DQN (value-based, off-policy), PPO (policy gradient, on-policy, clipped), A2C (actor-critic, on-policy) – one per main family |

---

## 5. Results (seed 0)

Greedy policy, average moves per game (success rate in brackets). **Bold** = optimal.

| Config (BFS optimum) | Random policy | Q-Learning | SARSA | DQN | PPO | A2C |
|---|---|---|---|---|---|---|
| N=30, 3S/3L (4) | 12.6 (84 %) | **4.0** (100 %) | **4.0** (100 %) | **4.0** (100 %) | **4.0** (100 %) | **4.0** (100 %) |
| N=50, 5S/5L (5) | 17.0 (49 %) | **5.0** (100 %) | **5.0** (100 %) | **5.0** (100 %) | **5.0** (100 %) | **5.0** (100 %) |
| N=100, 8S/8L, prescribed rewards (9) | 32.5 (24 %) | 36.0 (**0 %**) | 10.0 (100 %) | 36.0 (**0 %**) | 36.0 (**0 %**) | 11.0 (100 %) |
| N=100, ladder bonus = 0 (9) | 32.5 (24 %) | **9.0** (100 %) | 11.0 (100 %) | **9.0** (100 %) | **9.0** (100 %) | **9.0** (100 %) |

"36.0 (0 %)" means the agent never finished: it hit the 36-move limit while looping.
With *random* dice (no decisions at all) an average game takes ≈ 13.7 / 21.9 / 80.8 rolls (`stochastic_random_dice.csv`).

Convergence (training episode, then environment moves played until that point) and training time:

| Config | Q-Learning | SARSA | DQN | PPO | A2C |
|---|---|---|---|---|---|
| N=30 – episode | 315 | 311 | 1 158 | 1 047 | 1 173 |
| N=50 – episode | 1 000 | 927 | 1 824 | 1 079 | 946 |
| N=100 prescribed – episode | never | 3 370 | never | 934 (*later lost*) | 1 018 |
| N=100 ladder 0 – episode | 2 847 | 3 623 | 2 795 | 919 | 855 |
| N=100 training time (s) | 6 / 2 | 2 / 2 | 136 / 127 | 164 / 155 | 106 / 106 |

(training time for the prescribed / ladder-0 board; tabular agents need seconds, deep agents minutes.)
The full table with all columns is `Cleaned Data/results_table.csv`; plots are in `results/`.

---

## 6. Key findings

1. **On small and medium boards everything works.** All five algorithms reach the BFS optimum on N = 30 and N = 50. The tabular agents learn
   need roughly 1–4× fewer environment moves and 30–200× less wall-clock time than the neural networks.
2. **Reward hacking on N = 100.** The reward audit (notebook 01) finds a loop worth **+15 reward per lap**; Q-Learning's greedy policy actually gets stuck
   in another loop worth **+16 per 7 moves** (two ladders +20 each, one snake −20, four normal squares −4). With γ = 0.99 an endless loop is worth far more (≈ 235) than finishing (≈ 110).
   The agents are *optimal for the reward as written*; the reward is the problem.
3. **Removing the ladder bonus fixes it for every algorithm** (`exp3b`): all five reach 100 % success within 0–2 moves of the optimum.
4. **The collapse looks different per algorithm** (`results/reward_hacking_comparison.png`): PPO reaches ~100 % and then suddenly collapses (~episode 3 000);
   Q-Learning and DQN improve briefly and then decay to 0 %; A2C and SARSA stay at 100 % on seed 0.
5. **SARSA is not reliably safe.** In the 5-seed study SARSA solved the prescribed N = 100 board for only **2 of 5 seeds** (Q-Learning 0 of 5). On the
   ladder-0 board both solve all 5 seeds (Q-Learning always exactly optimal, SARSA ≈ 11 moves on average).
6. **Fewest moves ≠ highest reward.** A2C needs 11 moves on `exp3` but earns 134 reward, more than the 9–10-move routes (~112), because it collects more ladder bonuses.
7. **Convergence must be checked for stability.** PPO satisfies the convergence criterion at episode 934 on `exp3` but ends with only 7 % training success –
   hence the `final_train_success` column.

**Caveats:** the deep agents use one seed (so their N = 100 outcome with prescribed rewards is a single sample), one board per size, and untuned hyper-parameters.

---

## 7. Cleaned Data – file dictionary

| File | Produced by | Content |
|---|---|---|
| `boards.json` | 01 | For each config: `N`, `board_seed`, `snakes` {start: end}, `ladders`, full `rewards` dict, `bfs_rolls`, `bfs_dice`, `bfs_path`, `episode_limit`, `positive_loop` audit. **Input of notebooks 02 and 03.** |
| `board_jumps.csv` | 01 | One row per snake/ladder: `config, N, type, start, end, length, reward` |
| `board_summary.csv` | 01 | One row per board: size, counts, rewards, BFS optimum and dice, episode limit, positive-loop flag |
| `stochastic_random_dice.csv` | 01 | Mean rolls and success % with random dice (2 000 games per board) |
| `results_tabular.csv` | 02 | Random policy, Q-Learning, SARSA: `avg_moves, success_rate, avg_reward, noisy_success, bfs_moves, converged_at, train_seconds, gap_vs_bfs` |
| `results_tabular_multiseed.csv` | 02 | Q-Learning / SARSA for 5 agent seeds |
| `results_deep.csv` | 03 | Same columns for DQN, PPO, A2C |
| `policies_deep.csv` | 03 | Greedy dice value of every deep agent for every square |
| `results_table.csv` | 04 | **Everything merged** + `steps_at_convergence`, `final_train_success` |
| `training_histories/histories_{tabular,deep}_<config>.csv` | 02 / 03 | One row per training episode: `algo, episode, reward, moves, success` |

Column meaning: `gap_vs_bfs` = greedy moves − BFS optimum (0 = optimal) · `success_rate` = share of greedy games that reached the goal inside the move limit ·
`noisy_success` = same with 10 % random dice · `converged_at` = first training episode meeting the convergence criterion (empty = never).

---

## 8. Reproducibility notes
* Boards are reproducible from `board_seed`; notebook 01 checks that regenerated boards equal the saved `boards.json`.
* The tabular training histories are **bit-identical** to the ones produced by the original `experiments.py` (verified).
* *One small fix compared with the original code:* `run_episode` now seeds the action-space RNG, so random-action evaluations (the "Random policy" row and the 10 % noisy evaluation) are repeatable.
  The random-policy numbers therefore differ slightly from the first version of this project (e.g. 84 % instead of 82 % on N = 30); learned-policy results are unchanged.
* Deep-RL results depend on the PyTorch / Stable-Baselines3 version and CPU; re-running with `FORCE_RETRAIN = True` may give slightly different numbers.
* Seed study: change `SEEDS` in notebook 02 (section 11) for more seeds.

## 9. Ideas for extension
Random-dice mode with value iteration as exact solver · reward shaping that forbids loops (e.g. penalise revisiting squares) ·
several boards per training run to test generalisation · hyper-parameter tuning and multiple seeds for DQN/PPO/A2C.
