import numpy as np
import pandas as pd
import gymnasium as gym
from common import sharpe, sortino, max_dd


class PortfolioCashEnv(gym.Env):
    def __init__(self, F, R, cost=0.001, episode_len=252, random_start=True,
                 kappa=0.0, smooth=0.0, lam=0.0, allow_cash=True):
        self.X = F.values.astype(np.float32)
        base_R = R.values.astype(np.float32)
        self.allow_cash = allow_cash

        if allow_cash:
            cash_col = np.zeros((base_R.shape[0], 1), dtype=np.float32)
            self.R = np.hstack([base_R, cash_col])
        else:
            self.R = base_R

        self.dim = self.R.shape[1]
        self.cost = cost
        self.random_start = random_start
        self.kappa = kappa
        self.smooth = smooth
        self.lam = lam
        self.L = episode_len if random_start else len(self.X) - 1

        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (self.X.shape[1] + self.dim,), np.float32
        )
        self.action_space = gym.spaces.Box(-5.0, 5.0, (self.dim,), np.float32)

    def _obs(self):
        return np.concatenate([self.X[self.t], self.w]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        max_start = len(self.X) - self.L - 1
        self.t0 = int(self.np_random.integers(0, max_start)) if self.random_start else 0
        self.t = self.t0
        self.w = np.ones(self.dim, dtype=np.float32) / self.dim
        return self._obs(), {}

    def step(self, action):
        a = np.asarray(action, dtype=np.float32)
        e = np.exp(a - np.max(a))
        w_tgt = e / e.sum()

        w_new = self.smooth * self.w + (1.0 - self.smooth) * w_tgt
        turnover = float(np.abs(w_new - self.w).sum())

        gross = float(w_new @ self.R[self.t])
        net = max((1.0 - self.cost * turnover) * (1.0 + gross), 1e-8)

        reward = float(np.log(net) - self.kappa * turnover - self.lam * ((net - 1.0) ** 2))

        self.w = (w_new * (1.0 + self.R[self.t]) / (1.0 + gross)).astype(np.float32)
        self.w /= self.w.sum()

        self.t += 1
        truncated = (self.t - self.t0) >= self.L
        cash_weight = float(self.w[-1]) if self.allow_cash else 0.0

        return (
            self._obs(),
            reward,
            False,
            truncated,
            {"net_ret": net - 1.0, "turnover": turnover, "cash_weight": cash_weight},
        )


def full_metrics(rets: pd.Series, turns: pd.Series | None = None, name: str = "") -> dict:
    n_days = len(rets)
    cagr = (1.0 + rets).prod() ** (252.0 / max(n_days, 1)) - 1.0
    vol = rets.std() * np.sqrt(252.0)
    return {
        "Stratégie": name,
        "CAGR": cagr,
        "Rdt_ann": rets.mean() * 252.0,
        "Vol": vol,
        "Sharpe": sharpe(rets),
        "Sortino": sortino(rets),
        "MaxDD": max_dd(rets),
        "Turnover_j": turns.mean() if turns is not None else np.nan,
        "Turnover_an": turns.mean() * 252.0 if turns is not None else np.nan,
    }