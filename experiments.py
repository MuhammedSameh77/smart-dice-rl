"""Run all experiments: 3 board configurations x {Q-Learning, SARSA, DQN, PPO, A2C}.

    python experiments.py                       # everything (needs stable-baselines3)
    python experiments.py --algos qlearning sarsa   # tabular only (no PyTorch needed)
    python experiments.py --quick               # fast smoke test
"""
import argparse, json, os, time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from smart_dice_env import SmartDiceEnv, evaluate_policy, run_episode
from tabular_agents import train_tabular

CONFIGS = {  # name: (N, snakes, ladders, reward overrides)
    "exp1_N30": (30, 3, 3, {}),
    "exp2_N50": (50, 5, 5, {}),
    "exp3_N100": (100, 8, 8, {}),
    # Same board as exp3, but the +20 ladder bonus is removed. With the prescribed rewards this
    # board contains a positive-reward LOOP (2 ladders +40, 1 snake -20) that agents exploit.
    "exp3b_N100_ladder0": (100, 8, 8, dict(ladder=0.0)),
}
TAB_EPISODES = {30: 2000, 50: 5000, 100: 15000}
SB3_STEPS = {30: 30_000, 50: 80_000, 100: 250_000}
LABEL = {"qlearning": "Q-Learning", "sarsa": "SARSA", "dqn": "DQN", "ppo": "PPO", "a2c": "A2C"}
COLOR = {"qlearning": "tab:blue", "sarsa": "tab:orange", "dqn": "tab:green",
         "ppo": "tab:red", "a2c": "tab:purple"}


def moving_avg(x, w):
    x = np.asarray(x, float)
    w = max(1, min(w, len(x)))
    return np.convolve(x, np.ones(w) / w, mode="valid")


def convergence_episode(hist, bfs_moves, w=100, min_success=0.90, max_ratio=1.5):
    """First episode at which the rolling-100 success rate >= 90% AND the rolling-100 mean
    episode length <= 1.5 x the BFS-optimal number of rolls (training metrics, epsilon included)."""
    if len(hist["success"]) < w:
        return None
    ok = (moving_avg(hist["success"], w) >= min_success) & \
         (moving_avg(hist["moves"], w) <= max_ratio * bfs_moves)
    idx = np.flatnonzero(ok)
    return int(idx[0] + w) if len(idx) else None


# ------------------------------------------------------------------ board drawing
def draw_board(ax, env, path=None, title=""):
    cols, n = 10, env.n
    rows = int(np.ceil(n / cols))

    def xy(s):
        r, c = (s - 1) // cols, (s - 1) % cols
        if r % 2 == 1:
            c = cols - 1 - c
        return c + 0.5, r + 0.5
    for s in range(1, n + 1):
        x, y = xy(s)
        face = "#f4f4f4" if s % 2 else "#e2e8f0"
        if s == n:
            face = "#fde68a"
        ax.add_patch(Rectangle((x - .5, y - .5), 1, 1, fc=face, ec="#aaa", lw=.5))
        ax.text(x - .42, y + .38, str(s), fontsize=6, va="center", color="#555")
    for a, b in env.ladders.items():
        ax.annotate("", xy=xy(b), xytext=xy(a), arrowprops=dict(arrowstyle="-|>", color="green", lw=2))
    for a, b in env.snakes.items():
        ax.annotate("", xy=xy(b), xytext=xy(a),
                    arrowprops=dict(arrowstyle="-|>", color="red", lw=2, connectionstyle="arc3,rad=.25"))
    if path is not None:
        p = np.array([xy(s) for s in path])
        ax.plot(p[:, 0], p[:, 1], "-o", color="royalblue", ms=3, lw=1.2, alpha=.8)
    ax.set_xlim(0, cols); ax.set_ylim(0, rows); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=9)


def plot_boards(env, policies, bfs, outdir, name):
    fig, axes = plt.subplots(1, 3, figsize=(16, 2.0 + 1.5 * np.ceil(env.n / 10) / 2.5))
    rnd = run_episode(env, lambda o: env.action_space.sample(), epsilon=0, seed=0)
    draw_board(axes[0], env, rnd["path"][:80], f"Random policy (untrained): {rnd['moves']} moves, "
               f"{'goal' if rnd['success'] else 'did NOT finish'}")
    best = policies.get("qlearning") or next(iter(policies.values()))
    ep = run_episode(env, best, seed=0)
    draw_board(axes[1], env, ep["path"], f"Learned policy (Q-Learning): {ep['moves']} moves")
    draw_board(axes[2], env, bfs[1], f"BFS optimum: {bfs[0]} moves")
    fig.tight_layout(); fig.savefig(f"{outdir}/{name}_board.png", dpi=130); plt.close(fig)


# ------------------------------------------------------------------ learning-curve plots
def plot_curves(hists, outdir, name, algos, suffix, window=100):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for algo in algos:
        h = hists[algo]
        for ax, key in zip(axes, ("reward", "moves", "success")):
            y = moving_avg(h[key], window)
            ax.plot(np.arange(len(y)) + min(window, len(h[key])), y, label=LABEL[algo], color=COLOR[algo])
    for ax, t in zip(axes, ("Total reward per episode", "Moves per episode", "Success rate")):
        ax.set_title(f"{t} (moving avg {window})"); ax.set_xlabel("Training episode"); ax.grid(alpha=.3)
    axes[0].legend()
    fig.suptitle(name); fig.tight_layout(); fig.savefig(f"{outdir}/{name}_{suffix}.png", dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ stochastic (random dice)
def stochastic_baseline(cfgs, n_games=2000):
    rows = []
    for name, (n, s, l, rw) in cfgs.items():
        env = SmartDiceEnv(n, n_snakes=s, n_ladders=l, board_seed=2, rewards=rw, random_dice=True, max_steps=20 * n)
        res = [run_episode(env, lambda o: 0, seed=i) for i in range(n_games)]
        rows.append(dict(config=name, mean_rolls=np.mean([r["moves"] for r in res if r["success"]]),
                         success_pct=100 * np.mean([r["success"] for r in res])))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algos", nargs="+", default=["qlearning", "sarsa", "dqn", "ppo", "a2c"])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--board-seed", type=int, default=2)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    scale = 0.1 if args.quick else 1.0
    deep = [a for a in args.algos if a in ("dqn", "ppo", "a2c")]
    if deep:
        from sb3_agents import sb3_policy, train_sb3

    rows, boards = [], {}
    for name in args.configs:
        n, ns, nl, rw = CONFIGS[name]
        env0 = SmartDiceEnv(n, n_snakes=ns, n_ladders=nl, board_seed=args.board_seed, rewards=rw)
        bfs = env0.optimal()
        limit = max(20, 4 * bfs[0])        # episode limit: a game must finish within this many moves
        mk = lambda: SmartDiceEnv(n, n_snakes=ns, n_ladders=nl, board_seed=args.board_seed,
                                  rewards=rw, max_steps=limit)
        boards[name] = dict(N=n, snakes=env0.snakes, ladders=env0.ladders, bfs_rolls=bfs[0], bfs_dice=bfs[2])
        print(f"\n=== {name}: N={n}, snakes={env0.snakes}, ladders={env0.ladders}, BFS optimum={bfs[0]} rolls")
        hists, policies = {}, {}
        rnd = evaluate_policy(mk(), lambda o: 0, 100, epsilon=1.0)
        rows.append(dict(config=name, algo="Random policy", train_episodes=0, **rnd, noisy_success=rnd["success_rate"],
                         bfs_moves=bfs[0], converged_at=None, train_seconds=0))
        for algo in args.algos:
            t0, env = time.time(), mk()
            if algo in ("qlearning", "sarsa"):
                Q, hist = train_tabular(env, algo, int(TAB_EPISODES[n] * scale), seed=args.seed)
                policy = lambda o, Q=Q: int(np.argmax(Q[o]))
            else:
                model, hist = train_sb3(algo, env, int(SB3_STEPS[n] * scale), seed=args.seed)
                policy = sb3_policy(model)
            secs = time.time() - t0
            ev = evaluate_policy(mk(), policy, 100)                      # greedy, separate eval env
            noisy = evaluate_policy(mk(), policy, 200, epsilon=0.1)      # robustness: 10% random dice
            hists[algo], policies[algo] = hist, policy
            conv = convergence_episode(hist, bfs[0])
            rows.append(dict(config=name, algo=LABEL[algo], train_episodes=len(hist["reward"]), **ev,
                             noisy_success=noisy["success_rate"], bfs_moves=bfs[0], converged_at=conv,
                             train_seconds=round(secs, 1)))
            print(f"{LABEL[algo]:11s} episodes={len(hist['reward']):6d} eval moves={ev['avg_moves']:5.1f} "
                  f"(BFS {bfs[0]}) success={ev['success_rate']:.0%} reward={ev['avg_reward']:6.1f} "
                  f"converged@{conv} [{secs:.0f}s]")
        plot_curves(hists, args.outdir, name, args.algos, "all_algorithms")
        if {"qlearning", "sarsa"} <= set(args.algos):
            plot_curves(hists, args.outdir, name, ["qlearning", "sarsa"], "qlearning_vs_sarsa")
        plot_boards(mk(), policies, bfs, args.outdir, name)
        np.savez(f"{args.outdir}/{name}_histories.npz",
                 **{f"{a}_{k}": v for a, h in hists.items() for k, v in h.items()})

    df = pd.DataFrame(rows)
    df["gap_vs_bfs"] = df["avg_moves"] - df["bfs_moves"]
    df.to_csv(f"{args.outdir}/results_table.csv", index=False)
    stoch = stochastic_baseline({k: CONFIGS[k] for k in args.configs}, 500 if args.quick else 2000)
    stoch.to_csv(f"{args.outdir}/stochastic_random_dice.csv", index=False)
    json.dump(boards, open(f"{args.outdir}/boards.json", "w"), indent=1)
    pd.set_option("display.width", 200)
    print("\n", df.round(2).to_string(index=False), "\n\nRandom-dice baseline (Env B):\n", stoch.round(2))


if __name__ == "__main__":
    main()
