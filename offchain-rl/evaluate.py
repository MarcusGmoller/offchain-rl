\
import numpy as np
from stable_baselines3 import PPO
from envs.orderbook_env import SimpleLOBEnv

if __name__ == "__main__":
    env = SimpleLOBEnv(seed=123, episode_len=3000)
    model = PPO.load("models/ppo_lob.zip")
    obs, _ = env.reset()
    done = False
    rewards, equities = [], []
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(int(action))
        done = term or trunc
        rewards.append(r)
        equities.append(info["equity"])

    print(f"Total reward: {np.sum(rewards):.2f}")
    print(f"Equity change: {equities[-1]-equities[0]:.2f}")
