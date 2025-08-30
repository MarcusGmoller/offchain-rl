\
import csv
import os
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from envs.orderbook_env import SimpleLOBEnv

if __name__ == "__main__":
    os.makedirs("logs/eval", exist_ok=True)
    csv_path = "logs/eval/eval_trajectory.csv"
    png_path = "logs/eval/equity_plot.png"

    env = SimpleLOBEnv(seed=123, episode_len=3000)
    model = PPO.load("models/ppo_lob.zip")
    obs, _ = env.reset()
    done = False
    rows = []
    t = 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(int(action))
        done = term or trunc
        rows.append([t, r, info["equity"], info["pos"], info["cash"], info["mid"]])
        t += 1

    # Write CSV
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestep", "reward", "equity", "pos", "cash", "mid"])
        w.writerows(rows)

    # Plot equity over time
    equity = [row[2] for row in rows]
    plt.figure()
    plt.plot(equity)
    plt.xlabel("Timestep")
    plt.ylabel("Equity")
    plt.title("Equity during evaluation")
    plt.savefig(png_path, dpi=150, bbox_inches="tight")
    print(f"Wrote CSV: {csv_path}")
    print(f"Wrote plot: {png_path}")
