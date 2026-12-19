# Draft answers to the report questions (adapt to your own final numbers)

1. **Why an MDP?** The next square depends only on the current square and the chosen dice value
   (Markov property); there are states, actions, transitions, rewards and a discount factor.
2. **State vs action space.** State = where the token is (N squares). Action = what the agent
   chooses (dice 1..6). The state describes the situation; the action is the decision.
3. **Reward effect.** Step cost -1 pushes towards short games; +100 rewards finishing; -20 teaches
   snake avoidance. Badly balanced rewards can be exploited (ladder +20 / snake -20 loop on N=100).
4. **Epsilon-greedy.** Explores random dice values with probability epsilon so the agent discovers
   ladders/snakes; epsilon decays (1.0 -> 0.05) to shift from exploration to exploitation.
5. **Q-Learning vs SARSA.** Q-Learning is off-policy: it bootstraps from max_a' Q(s',a').
   SARSA is on-policy: it bootstraps from the action actually taken next (including exploration).
6. **Why different policies?** SARSA includes the cost of its own exploratory mistakes, so it can prefer safer routes
   (on N=100 with ladder bonus 0 it takes 11 moves vs Q-Learning's exact 9). Q-Learning learns the optimal greedy policy
   but trusts `max Q`. On the prescribed N=100 board, Q-Learning fell into the reward loop on all 5 seeds and SARSA on 3 of 5
   (notebook 02, section 11) - so SARSA's safety is a tendency, not a guarantee. DQN and PPO also looped (seed 0); A2C did not.
7. **Snakes/ladders effect.** Ladders create shortcuts (BFS optimum is only 4/5/9 rolls); snakes near
   the goal and positive reward loops make credit assignment harder. Position matters more than count.
8. **Fewer episodes?** Yes on small boards: convergence at ~300 (N=30), ~1000 (N=50), ~3000 (N=100)
   episodes; the greedy policy is often optimal before the training curve flattens.
9. **Bigger boards.** More states -> more episodes needed (roughly 10x from N=30 to N=100) and a
   tabular table grows linearly; DQN/PPO generalise but need more tuning and are slower per step.
10. **vs BFS.** BFS gives the guaranteed optimum on a known deterministic board in milliseconds.
    Learned policies match it (gap 0) on the tested boards (SARSA 1-2 moves worse on N=100).
    **Research question:** use RL when the dice are random, the board changes between episodes, or the
    model is unknown; use BFS/DP when the deterministic board is fully known (simpler, exact, cheaper).
    With random dice the average game takes ~14 / 22 / 81 rolls (results/stochastic_random_dice.csv).
