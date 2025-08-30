\
import gymnasium as gym
import numpy as np

class SimpleLOBEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self,
                 episode_len=2000,
                 fee_bp=2,
                 tick_size=0.5,
                 lot_size=1.0,
                 max_inventory=50.0,
                 latency_steps=1,
                 inv_penalty=1e-5,
                 seed: int = 42):
        super().__init__()
        self.episode_len = episode_len
        self.fee = fee_bp / 1e4
        self.tick = tick_size
        self.lot = lot_size
        self.max_inv = max_inventory
        self.latency = latency_steps
        self.inv_penalty = inv_penalty
        self.rng = np.random.default_rng(seed)

        self.levels = 5
        obs_dim = 5 + 2*self.levels + 2
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Discrete(5)

        self.t = 0
        self.mid = None
        self.pos = 0.0
        self.cash = 0.0
        self.pending_limit = None
        self.rets_window = np.zeros(5, dtype=np.float32)

    def _reset_lob(self):
        self.mid = 100.0
        self.spread = self.tick * 2
        self.bid_sizes = self.rng.integers(20, 100, size=self.levels).astype(np.float32)
        self.ask_sizes = self.rng.integers(20, 100, size=self.levels).astype(np.float32)

    def _simulate_flow(self):
        drift = 0.0
        vol = 0.05
        reversion = -0.01 * (self.mid - 100.0)
        dmid = drift + reversion + vol * self.rng.normal()
        old_mid = self.mid
        self.mid = max(self.tick, self.mid + dmid)

        self.spread = np.clip(self.spread + self.tick * self.rng.integers(-1, 2), self.tick, self.tick*6)

        def decay_sizes(sizes):
            decay = self.rng.random(self.levels) < 0.2
            sizes = sizes - decay * self.rng.integers(1, 5, size=self.levels)
            sizes = np.clip(sizes, 5, 200)
            return sizes.astype(np.float32)

        self.bid_sizes = decay_sizes(self.bid_sizes)
        self.ask_sizes = decay_sizes(self.ask_sizes)

        ret = (self.mid - old_mid) / old_mid
        self.rets_window = np.roll(self.rets_window, -1)
        self.rets_window[-1] = ret

    def _best_bid(self):
        return self.mid - self.spread/2

    def _best_ask(self):
        return self.mid + self.spread/2

    def _execute_market(self, side, qty):
        if side == "buy":
            price = self._best_ask()
            l1 = self.ask_sizes[0]
        else:
            price = self._best_bid()
            l1 = self.bid_sizes[0]

        slip = self.tick * (qty / max(l1, 1.0))
        trade_price = price + (slip if side == "buy" else -slip)

        notional = trade_price * qty
        fee = abs(notional) * self.fee

        if side == "buy":
            self.pos += qty
            self.cash -= (notional + fee)
            self.ask_sizes[0] = max(0.0, self.ask_sizes[0] - qty)
        else:
            self.pos -= qty
            self.cash += (notional - fee)
            self.bid_sizes[0] = max(0.0, self.bid_sizes[0] - qty)

    def _place_limit(self, side, qty, ttl=5):
        px = self._best_bid() if side == "buy" else self._best_ask()
        self.pending_limit = (side, px, qty, ttl)

    def _match_limit(self):
        if self.pending_limit is None:
            return
        side, px, qty, ttl = self.pending_limit
        l1 = self.bid_sizes[0] if side == "sell" else self.ask_sizes[0]
        fill_prob = np.clip(0.2 + 0.6 * (qty / (qty + l1 + 1e-6)), 0.1, 0.8)
        filled = 0.0
        if self.rng.random() < fill_prob:
            filled = qty * np.clip(self.rng.uniform(0.3, 1.0), 0.0, 1.0)

        fee = abs(px * filled) * self.fee
        notional = px * filled
        if side == "buy":
            self.pos += filled
            self.cash -= (notional + fee)
            self.ask_sizes[0] = max(0.0, self.ask_sizes[0] - filled)
        else:
            self.pos -= filled
            self.cash += (notional - fee)
            self.bid_sizes[0] = max(0.0, self.bid_sizes[0] - filled)

        ttl -= 1
        if ttl <= 0 or filled >= 0.999 * qty:
            self.pending_limit = None
        else:
            self.pending_limit = (side, px, qty - filled, ttl)

    def _mark_to_market(self):
        equity = self.cash + self.pos * self.mid
        return equity

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        self.pos = 0.0
        self.cash = 0.0
        self.pending_limit = None
        self.rets_window[:] = 0.0
        self._reset_lob()
        obs = self._get_obs()
        return obs, {}

    def _get_obs(self):
        obs = []
        obs.extend(self.rets_window.tolist())
        obs.extend((self.bid_sizes / 100.0).tolist())
        obs.extend((self.ask_sizes / 100.0).tolist())
        obs.append(self.pos / self.max_inv)
        obs.append(self.cash / (self.mid * 1000.0))
        return np.array(obs, dtype=np.float32)

    def step(self, action):
        prev_equity = self._mark_to_market()

        for _ in range(self.latency):
            self._simulate_flow()
            self._match_limit()

        if action == 1:
            self._execute_market("buy", self.lot)
        elif action == 2:
            self._execute_market("sell", self.lot)
        elif action == 3:
            self._place_limit("buy", self.lot)
        elif action == 4:
            self._place_limit("sell", self.lot)
        # 0 = hold

        self._simulate_flow()
        self._match_limit()

        equity = self._mark_to_market()
        pnl = equity - prev_equity
        inv_pen = -self.inv_penalty * abs(self.pos)

        reward = float(pnl + inv_pen)
        self.t += 1
        terminated = self.t >= self.episode_len
        truncated = False

        obs = self._get_obs()
        info = {
            "equity": equity,
            "pos": self.pos,
            "cash": self.cash,
            "mid": self.mid
        }
        if abs(self.pos) > self.max_inv:
            terminated = True
            reward -= 1.0

        return obs, reward, terminated, truncated, info

    def render(self):
        print(f"t={self.t} mid={self.mid:.2f} pos={self.pos:.1f} cash={self.cash:.2f}")
