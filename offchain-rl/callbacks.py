\
import csv
import os
from stable_baselines3.common.callbacks import BaseCallback

class CSVLoggerCallback(BaseCallback):
    """
    Logs per-step info to a CSV file during training.
    Works with VecEnvs: logs one row per env per step if info is present.
    Columns: global_step, env_idx, reward, done, equity, pos, cash, mid
    """
    def __init__(self, csv_path: str, verbose: int = 0):
        super().__init__(verbose)
        self.csv_path = csv_path
        self._file = None
        self._writer = None
        self._global_step = 0

    def _on_training_start(self) -> None:
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        self._file = open(self.csv_path, mode="w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(["global_step", "env_idx", "reward", "done", "equity", "pos", "cash", "mid"])

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards")
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        n_envs = len(rewards) if rewards is not None else 1

        for i in range(n_envs):
            info = infos[i] if i < len(infos) else {}
            equity = info.get("equity", "")
            pos = info.get("pos", "")
            cash = info.get("cash", "")
            mid = info.get("mid", "")
            rew = rewards[i] if rewards is not None else ""
            done = dones[i] if len(dones) > i else ""
            self._writer.writerow([self._global_step, i, rew, done, equity, pos, cash, mid])

        self._global_step += 1
        return True

    def _on_training_end(self) -> None:
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None
            self._writer = None
