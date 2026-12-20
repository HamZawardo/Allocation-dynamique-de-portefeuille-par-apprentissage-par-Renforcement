import numpy as np, pandas as pd, gymnasium as gym
from sklearn.preprocessing import StandardScaler
from pathlib import Path
ROOT    = Path(__file__).resolve().parents[1]
DATA    = ROOT / "data"
MODELS  = ROOT / "models"
RESULTS = ROOT / "results"

# ---------------------------------------------------------------- DONNÉES
def load_splits(train_end="1989", val_end="1999"):
    f = pd.read_csv(DATA / "features.csv", parse_dates=["Dates"], index_col="Dates")
    r = pd.read_csv(DATA / "returns.csv",  parse_dates=["Dates"], index_col="Dates")
    assert (f.index == r.index).all() and f.notna().all().all()
    scaler = StandardScaler().fit(f.loc[:train_end])           # train seul
    F = pd.DataFrame(scaler.transform(f), index=f.index, columns=f.columns)
    cut = {"train": (None, train_end),
           "val":   (str(int(train_end) + 1), val_end),
           "test":  (str(int(val_end) + 1), None)}
    return {k: (F.loc[a:b], r.loc[a:b]) for k, (a, b) in cut.items()}

# ------------------------------------------------------------ ENVIRONNEMENT
class PortfolioEnv(gym.Env):
    """
    Action : 10 scores -> softmax -> poids cibles.
    Règles de réalisme (identiques pour PPO / A2C / SAC) :
      cost   : frais proportionnels au turnover
      smooth : 0 = aucun lissage ; 0.9 = w_new = 0.9*w_courant + 0.1*w_cible
      kappa  : pénalité de turnover dans la récompense
      lam    : pénalité de risque, reward -= lam * r_net^2
               (estimateur de la variance : critère moyenne-variance)
    """
    def __init__(self, F, R, cost=0.001, episode_len=252, random_start=True,
                 kappa=0.0, smooth=0.0, lam=0.0):
        self.X = F.values.astype(np.float32)
        self.R = R.values.astype(np.float32)
        self.n = self.R.shape[1]
        self.cost, self.random_start = cost, random_start
        self.kappa, self.smooth, self.lam = kappa, smooth, lam
        self.L = episode_len if random_start else len(self.X) - 1
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.X.shape[1] + self.n,), np.float32)
        self.action_space = gym.spaces.Box(-5, 5, (self.n,), np.float32)

    def _obs(self):
        return np.concatenate([self.X[self.t], self.w]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t0 = int(self.np_random.integers(0, len(self.X) - self.L - 1)) if self.random_start else 0
        self.t, self.w = self.t0, np.ones(self.n) / self.n
        return self._obs(), {}

    def step(self, action):
        e = np.exp(action - np.max(action))
        w_tgt = e / e.sum()                                        # softmax
        w_new = self.smooth * self.w + (1 - self.smooth) * w_tgt   # lissage
        turnover = np.abs(w_new - self.w).sum()
        gross = float(w_new @ self.R[self.t])                      # rendement du jour t
        net = (1 - self.cost * turnover) * (1 + gross)
        reward = np.log(net) - self.kappa * turnover - self.lam * (net - 1) ** 2
        self.w = w_new * (1 + self.R[self.t]) / (1 + gross)        # dérive
        self.t += 1
        truncated = (self.t - self.t0) >= self.L
        return self._obs(), float(reward), False, truncated, {"net_ret": net - 1, "turnover": turnover}

# ------------------------------------------------------------- BACKTESTS
def run_backtest(model, F, R, **env_kw):
    """Rejoue la période sans apprendre. Renvoie (rendements nets, turnover journalier).
    env_kw doit être identique à celui de l'entraînement (cost, smooth, ...)."""
    env = PortfolioEnv(F, R, random_start=False, **env_kw)
    obs, _ = env.reset()
    rets, turns, done = [], [], False
    while not done:
        act = model.predict(obs, deterministic=True)[0]
        obs, _, _, done, info = env.step(act)
        rets.append(info["net_ret"]); turns.append(info["turnover"])
    idx = R.index[:len(rets)]
    return pd.Series(rets, index=idx), pd.Series(turns, index=idx)

def equal_weight(R, cost=0.001):
    """Rééquilibré chaque jour vers 1/N, avec frais."""
    X, n = R.values, R.shape[1]
    w, rets, turns = np.ones(n) / n, [], []
    for t in range(len(X)):
        turn = np.abs(np.ones(n) / n - w).sum()
        gross = (np.ones(n) / n) @ X[t]
        rets.append((1 - cost * turn) * (1 + gross) - 1); turns.append(turn)
        w = (np.ones(n) / n) * (1 + X[t]) / (1 + gross)
    return pd.Series(rets, index=R.index), pd.Series(turns, index=R.index)

def buy_and_hold(R):
    """1/N au départ, plus aucune transaction."""
    X, n = R.values, R.shape[1]
    w, rets = np.ones(n) / n, []
    for t in range(len(X)):
        gross = w @ X[t]
        rets.append(gross)
        w = w * (1 + X[t]) / (1 + gross)
    return pd.Series(rets, index=R.index), pd.Series(0.0, index=R.index)

# -------------------------------------------------------------- MÉTRIQUES
def sharpe(x):  return np.sqrt(252) * x.mean() / x.std()
def sortino(x): return np.sqrt(252) * x.mean() / x[x < 0].std()
def max_dd(x):
    c = (1 + x).cumprod()
    return (c / c.cummax() - 1).min()

def summary(x, turns=None, name=""):
    t = f" | Turnover {turns.mean():.3f}/j" if turns is not None else ""
    return (f"{name:14s} | Rdt {x.mean()*252:6.1%} | Vol {x.std()*np.sqrt(252):6.1%} "
            f"| Sharpe {sharpe(x):5.2f} | Sortino {sortino(x):5.2f} | MaxDD {max_dd(x):6.1%}{t}")
def select_features(data, keep=("volatility",)):
    """Garde seulement les colonnes dont le nom commence par un des préfixes."""
    out = {}
    for k, (F, R) in data.items():
        cols = [c for c in F.columns if c.startswith(keep)]
        out[k] = (F[cols], R)
    return out