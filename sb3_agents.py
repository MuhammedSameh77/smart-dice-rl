"""Deep RL agents from Stable-Baselines3: DQN, PPO, A2C (the three DRL algorithms compared)."""
import numpy as np
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

ALGOS = {"dqn": DQN, "ppo": PPO, "a2c": A2C}

HYPERPARAMS = {
    # value-based, off-policy, replay buffer + target network
    "dqn": dict(learning_rate=1e-3, buffer_size=50_000, learning_starts=1_000, batch_size=64,
                gamma=0.99, train_freq=4, target_update_interval=500,
                exploration_fraction=0.4, exploration_final_eps=0.05,
                policy_kwargs=dict(net_arch=[64, 64])),
    # policy-gradient, on-policy, clipped surrogate objective
    "ppo": dict(learning_rate=3e-4, n_steps=512, batch_size=64, n_epochs=10, gamma=0.99,
                ent_coef=0.01, policy_kwargs=dict(net_arch=[64, 64])),
    # synchronous advantage actor-critic
    "a2c": dict(learning_rate=7e-4, n_steps=16, gamma=0.99, ent_coef=0.01,
                policy_kwargs=dict(net_arch=[64, 64])),
}


class EpisodeLogger(BaseCallback):
    """Records reward / length / success of every finished training episode."""

    def __init__(self):
        super().__init__()
        self.reward, self.moves, self.success = [], [], []

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode" in info:                       # added by the Monitor wrapper
                self.reward.append(info["episode"]["r"])
                self.moves.append(info["episode"]["l"])
                self.success.append(float(info.get("success", False)))
        return True


def train_sb3(algo, env, total_timesteps, seed=0):
    """`env` is a SmartDiceEnv. Discrete observations are one-hot encoded automatically by SB3."""
    model = ALGOS[algo]("MlpPolicy", Monitor(env), seed=seed, verbose=0, device="cpu",
                        **HYPERPARAMS[algo])
    logger = EpisodeLogger()
    model.learn(total_timesteps=total_timesteps, callback=logger)
    hist = dict(reward=np.array(logger.reward), moves=np.array(logger.moves),
                success=np.array(logger.success))
    return model, hist


def sb3_policy(model):
    return lambda obs: int(model.predict(np.array(obs), deterministic=True)[0])
