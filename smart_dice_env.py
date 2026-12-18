"""Smart Dice Board Game - Gymnasium environment, BFS optimum and evaluation helpers.

Core version (deterministic): the AGENT CHOOSES the dice value (action a in {0..5} -> dice a+1).
Optional random-dice mode: the environment rolls the dice and the action is ignored.

Documented rules
----------------
* State        : current square (1..N), exposed to the agent as Discrete(N) = square - 1.
* Action       : Discrete(6), dice value = action + 1.
* Invalid move : target > N  -> the agent STAYS in place, reward -10 (the move still counts).
* Jumps        : a ladder / snake is applied immediately after landing (no chaining, because
                 all jump endpoints are distinct squares).
* Rewards      : goal +100, ladder +20, normal square -1, snake -20, invalid -10.
* Termination  : reaching square N (terminated). Episode is truncated after `max_steps` moves.
"""
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

DEFAULT_REWARDS = dict(goal=100.0, ladder=20.0, normal=-1.0, snake=-20.0, invalid=-10.0)


# --------------------------------------------------------------------------- board utilities
def _jump_map(snakes, ladders):
    jumps = dict(ladders)
    jumps.update(snakes)
    return jumps


def bfs_optimal(n, snakes, ladders):
    """Minimum number of rolls from square 1 to square N when the agent picks every dice value.

    Returns (rolls, squares_path, dice_sequence) or (None, None, None) if N is unreachable.
    """
    jumps = _jump_map(snakes, ladders)
    prev = {1: None}
    queue = deque([1])
    while queue:
        s = queue.popleft()
        if s == n:
            break
        for d in range(1, 7):
            t = s + d
            if t > n:
                continue
            t = jumps.get(t, t)
            if t not in prev:
                prev[t] = (s, d)
                queue.append(t)
    if n not in prev:
        return None, None, None
    path, dice, cur = [n], [], n
    while prev[cur] is not None:
        cur, d = prev[cur]
        path.append(cur)
        dice.append(d)
    return len(dice), path[::-1], dice[::-1]


def make_board(n, n_snakes, n_ladders, seed=0, min_jump=3):
    """Random but reproducible board. All jump endpoints are distinct squares in 2..N-1,
    ladders go up, snakes go down, and the goal is guaranteed to be reachable."""
    rng = np.random.default_rng(seed)
    need = 2 * (n_snakes + n_ladders)
    while True:
        pts = rng.choice(np.arange(2, n), size=need, replace=False).reshape(-1, 2)
        pts.sort(axis=1)
        if np.any(pts[:, 1] - pts[:, 0] < min_jump):
            continue
        ladders = {int(lo): int(hi) for lo, hi in pts[:n_ladders]}
        snakes = {int(hi): int(lo) for lo, hi in pts[n_ladders:]}
        if bfs_optimal(n, snakes, ladders)[0] is not None:
            return snakes, ladders


# --------------------------------------------------------------------------- environment
class SmartDiceEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, n=30, snakes=None, ladders=None, n_snakes=3, n_ladders=3, board_seed=0,
                 max_steps=None, random_dice=False, rewards=None, render_mode=None):
        super().__init__()
        self.n = n
        if snakes is None or ladders is None:
            snakes, ladders = make_board(n, n_snakes, n_ladders, board_seed)
        self.snakes, self.ladders = dict(snakes), dict(ladders)
        self.jumps = _jump_map(self.snakes, self.ladders)
        self.max_steps = max_steps or 3 * n
        self.random_dice = random_dice
        self.rewards = {**DEFAULT_REWARDS, **(rewards or {})}
        self.render_mode = render_mode
        self.observation_space = spaces.Discrete(n)
        self.action_space = spaces.Discrete(6)
        self.pos, self.steps = 1, 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.pos, self.steps = 1, 0
        return self.pos - 1, {"square": self.pos}

    def step(self, action):
        dice = int(self.np_random.integers(1, 7)) if self.random_dice else int(action) + 1
        self.steps += 1
        R, target, terminated = self.rewards, self.pos + dice, False
        if target > self.n:                                  # invalid: stay, penalty
            reward, event = R["invalid"], "invalid"
        else:
            self.pos = target
            if self.pos == self.n:
                reward, event, terminated = R["goal"], "goal", True
            elif self.pos in self.ladders:
                self.pos = self.ladders[self.pos]
                reward, event = R["ladder"], "ladder"
            elif self.pos in self.snakes:
                self.pos = self.snakes[self.pos]
                reward, event = R["snake"], "snake"
            else:
                reward, event = R["normal"], "normal"
        truncated = (not terminated) and self.steps >= self.max_steps
        info = {"square": self.pos, "dice": dice, "event": event, "success": terminated}
        return self.pos - 1, float(reward), terminated, truncated, info

    def render(self):
        return f"square {self.pos}/{self.n} | snakes {self.snakes} | ladders {self.ladders}"

    def optimal(self):
        return bfs_optimal(self.n, self.snakes, self.ladders)


# --------------------------------------------------------------------------- evaluation
def run_episode(env, policy, epsilon=0.0, seed=None, record=False):
    """Play one game. `policy(obs)->action`. With prob. epsilon a random action is taken."""
    obs, _ = env.reset(seed=seed)
    total, done, path = 0.0, False, [1]
    while not done:
        a = env.action_space.sample() if (epsilon > 0 and env.np_random.random() < epsilon) \
            else policy(obs)
        obs, r, term, trunc, info = env.step(a)
        total += r
        done = term or trunc
        path.append(info["square"])
    return dict(reward=total, moves=env.steps, success=bool(term), path=path)


def evaluate_policy(env, policy, n_episodes=100, epsilon=0.0, seed=12345):
    res = [run_episode(env, policy, epsilon, seed=seed + i) for i in range(n_episodes)]
    return dict(avg_moves=float(np.mean([r["moves"] for r in res])),
                success_rate=float(np.mean([r["success"] for r in res])),
                avg_reward=float(np.mean([r["reward"] for r in res])))
