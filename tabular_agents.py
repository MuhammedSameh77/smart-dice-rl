"""Tabular Q-Learning (off-policy) and SARSA (on-policy) with epsilon-greedy exploration."""
import numpy as np


def epsilon_greedy(Q, s, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(Q.shape[1]))
    q = Q[s]
    return int(rng.choice(np.flatnonzero(q == q.max())))      # random tie-breaking


def train_tabular(env, algo, episodes, alpha=0.2, gamma=0.99,
                  eps_start=1.0, eps_end=0.05, eps_frac=0.6, seed=0):
    assert algo in ("qlearning", "sarsa")
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    decay = (eps_end / eps_start) ** (1.0 / (eps_frac * episodes))
    eps = eps_start
    hist = dict(reward=np.zeros(episodes), moves=np.zeros(episodes), success=np.zeros(episodes))
    for ep in range(episodes):
        s, _ = env.reset(seed=seed if ep == 0 else None)
        a = epsilon_greedy(Q, s, eps, rng)
        total, done = 0.0, False
        while not done:
            s2, r, term, trunc, info = env.step(a)
            a2 = epsilon_greedy(Q, s2, eps, rng)
            if term:                                          # no bootstrap at terminal state
                target = r
            elif algo == "qlearning":
                target = r + gamma * Q[s2].max()              # max over next actions
            else:
                target = r + gamma * Q[s2, a2]                # action actually taken next
            Q[s, a] += alpha * (target - Q[s, a])
            s, a, total, done = s2, a2, total + r, term or trunc
        hist["reward"][ep], hist["moves"][ep], hist["success"][ep] = total, env.steps, float(term)
        eps = max(eps_end, eps * decay)
    return Q, hist
