\
import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from envs.orderbook_env import SimpleLOBEnv
from callbacks import CSVLoggerCallback

def make_env(seed=0):
    def _f():
        return SimpleLOBEnv(seed=seed)
    return _f

if __name__ == "__main__":
    log_dir = os.path.join("logs", "ppo")
    os.makedirs(log_dir, exist_ok=True)

    env = DummyVecEnv([make_env(i) for i in range(4)])
    env = VecMonitor(env)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        n_steps=2048,
        batch_size=256,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        learning_rate=3e-4,
        tensorboard_log=log_dir,
    )

    csv_cb = CSVLoggerCallback(csv_path=os.path.join(log_dir, "training_steps.csv"))
    # Optional: give a name for TensorBoard runs
    model.learn(total_timesteps=500_000, callback=csv_cb, tb_log_name="run1")

    os.makedirs("models", exist_ok=True)
    model.save("models/ppo_lob.zip")
    print("Saved model to models/ppo_lob.zip")
    print(f"CSV log at {os.path.join(log_dir, 'training_steps.csv')}")
    print(f"TensorBoard log dir: {log_dir}")
