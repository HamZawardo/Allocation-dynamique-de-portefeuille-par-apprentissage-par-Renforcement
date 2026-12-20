import numpy as np, pandas as pd, gymnasium as gym
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import joblib
import json

try:
    ROOT = Path(__file__).resolve().parent
except NameError:                      # notebook
    ROOT = Path.cwd()
DATA    = ROOT / "data"
MODELS  = ROOT / "models"
RESULTS = ROOT / "results"
TDAYS   = 252

# ---------------------------------------------------------------- DONNÉES
def load_splits(train_end="1989", val_end="1999", clip=5.0):

    """Découpage chronologique. Scaler ajusté sur le train uniquement.
    Les features standardisées sont clippées à +-clip."""

    # 1. Chargement des données
    f = pd.read_csv(
        DATA / "features.csv",
        parse_dates=["Dates"],
        index_col="Dates"
    )

    r = pd.read_csv(
        DATA / "returns.csv",
        parse_dates=["Dates"],
        index_col="Dates"
    )

    # 2. Vérifications
    if not f.index.equals(r.index):
        raise ValueError("features.csv et returns.csv n'ont pas le même index")

    if f.isna().any().any() or r.isna().any().any():
        raise ValueError("NaN détectés dans les données")

    # 3. Standardisation : ajustement sur le train uniquement
    scaler = StandardScaler().fit(f.loc[:train_end])

    # 4. Création du dossier models
    MODELS.mkdir(parents=True, exist_ok=True)

    # 5. Sauvegarde du scaler
    joblib.dump(scaler, MODELS / "scaler.pkl")

    # 6. Sauvegarde de l'ordre des features
    with open(MODELS / "feature_columns.json", "w") as file:
        json.dump(list(f.columns), file)

    # 7. Sauvegarde de l'ordre des actifs
    with open(MODELS / "asset_columns.json", "w") as file:
        json.dump(list(r.columns), file)

    # 8. Transformation des features
    F = pd.DataFrame(
        scaler.transform(f),
        index=f.index,
        columns=f.columns
    )

    # 9. Clipping
    if clip is not None:
        F = F.clip(-clip, clip)

    # 10. Découpage chronologique
    cut = {
        "train": (None, train_end),
        "val": (str(int(train_end) + 1), val_end),
        "test": (str(int(val_end) + 1), None)
    }

    return {
        k: (F.loc[a:b], r.loc[a:b])
        for k, (a, b) in cut.items()
    }

    

def select_features(data, keep=("volatility",)):
    """Garde seulement les colonnes dont le nom commence par un des préfixes."""
    out = {}
    for k, (F, R) in data.items():
        cols = [c for c in F.columns if c.startswith(keep)]
        if not cols:
            raise ValueError(f"Aucune colonne ne commence par {keep}")
        out[k] = (F[cols], R)
    return out

# ------------------------------------------------------------ ENVIRONNEMENT
def _cap_weights(w, m):
    """Plafonne les poids à m en redistribuant l'excédent au prorata (water-filling)."""
    w = w.copy()
    for _ in range(len(w)):
        over = w > m + 1e-12
        if not over.any():
            break
        excess = (w[over] - m).sum()
        w[over] = m
        free = ~over & (w < m)
        base = w[free] + 1e-12                   # évite la division par zéro
        w[free] += excess * base / base.sum()
    return w

class PortfolioEnv(gym.Env):
    """
    Convention temporelle : à t, l'agent observe X[t] (information <= t-1 supposée,
    à garantir dans features.csv) et est payé avec R[t].

    Action : n scores dans [-1, 1] -> softmax(temp * score) -> poids cibles.
    Règles de réalisme (identiques pour PPO / A2C / SAC) :
      cost         : frais proportionnels au turnover
      smooth       : 0 = aucun lissage ; 0.9 = w_new = 0.9*w_courant + 0.1*w_cible
      kappa        : pénalité de turnover (unités brutes, avant reward_scale)
      lam          : pénalité de risque, reward -= lam * r_net^2 (unités brutes)
      temp         : température du softmax (plus haut = poids plus concentrés)
      max_w        : plafond de poids par actif (None = pas de plafond)
      reward_scale : multiplie la récompense finale (ex. 100 -> rendement en %).
                     kappa et lam gardent leur sens, ils sont mis à l'échelle avec le reste.
    """
    metadata = {"render_modes": []}

    def __init__(self, F, R, cost=0.001, episode_len=252, random_start=True,
                 kappa=0.0, smooth=0.0, lam=0.0, temp=5.0, max_w=None,
                 reward_scale=100.0):
        super().__init__()
        self.X = F.values.astype(np.float32)
        self.R = R.values.astype(np.float32)
        if len(self.X) != len(self.R):
            raise ValueError("F et R doivent avoir la même longueur")
        self.n = self.R.shape[1]
        self.cost, self.random_start = cost, random_start
        self.kappa, self.smooth, self.lam = kappa, smooth, lam
        self.temp, self.max_w, self.reward_scale = temp, max_w, reward_scale
        if max_w is not None and max_w * self.n < 1:
            raise ValueError("max_w * n doit être >= 1")
        # random_start : épisodes de L jours ; sinon on rejoue tous les jours (L = T)
        self.L = episode_len if random_start else len(self.X)
        if random_start and len(self.X) <= self.L + 1:
            raise ValueError(f"Période trop courte ({len(self.X)} j) pour episode_len={self.L}")
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.X.shape[1] + self.n,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.n,), np.float32)

    def _obs(self):
        t = min(self.t, len(self.X) - 1)       # obs terminale : valeur sans importance
        return np.concatenate([self.X[t], self.w]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t0 = int(self.np_random.integers(0, len(self.X) - self.L - 1)) if self.random_start else 0
        self.t, self.w = self.t0, np.ones(self.n) / self.n
        return self._obs(), {}

    def _target(self, action):
        a = self.temp * np.asarray(action, dtype=np.float64)
        e = np.exp(a - a.max())
        w = e / e.sum()                                            # softmax
        return _cap_weights(w, self.max_w) if self.max_w is not None else w

    def step(self, action):
        w_tgt = self._target(action)
        w_new = self.smooth * self.w + (1 - self.smooth) * w_tgt   # lissage
        turnover = np.abs(w_new - self.w).sum()
        gross = float(w_new @ self.R[self.t])                      # rendement du jour t
        net = (1 - self.cost * turnover) * (1 + gross)
        reward = np.log(net) - self.kappa * turnover - self.lam * (net - 1) ** 2
        self.w = w_new * (1 + self.R[self.t]) / (1 + gross)        # dérive
        self.t += 1
        truncated = (self.t - self.t0) >= self.L
        return (self._obs(), float(self.reward_scale * reward), False, truncated,
                {"net_ret": net - 1, "turnover": turnover})

# ------------------------------------------------------------- BACKTESTS

def run_backtest(model, F, R, **env_kw):
    """Backtest complet : rendements, turnover et poids quotidiens."""

    env_kw.pop("random_start", None)

    env = PortfolioEnv(F, R, random_start=False, **env_kw)

    obs, _ = env.reset()

    rets, turns, weights = [], [], []
    done = False

    while not done:

        # Action déterministe du modèle
        act = model.predict(obs, deterministic=True)[0]

        # Poids cibles choisis par SAC
        target_weights = env._target(act)

        # Exécution d'une journée
        obs, _, _, done, info = env.step(act)

        rets.append(info["net_ret"])
        turns.append(info["turnover"])

        # Poids réellement détenus après la dérive du marché
        weights.append(env.w.copy())

    idx = R.index[:len(rets)]

    returns = pd.Series(rets, index=idx)
    turnover = pd.Series(turns, index=idx)

    weights = pd.DataFrame(
        weights,
        index=idx,
        columns=R.columns
    )

    return returns, turnover, weights


# ------------------------------------------------------------- STRATEGIES DE REFERENCE

def equal_weight(R, cost=0.001):
    """Portefeuille équipondéré avec rééquilibrage quotidien."""

    n = R.shape[1]
    target_weights = np.ones(n) / n

    w = target_weights.copy()

    rets = []
    turns = []

    for t in range(len(R)):
        turnover = np.abs(target_weights - w).sum()

        gross = float(target_weights @ R.iloc[t].values)
        net = (1 - cost * turnover) * (1 + gross)

        rets.append(net - 1)
        turns.append(turnover)

        w = target_weights * (1 + R.iloc[t].values) / (1 + gross)

    return (
        pd.Series(rets, index=R.index),
        pd.Series(turns, index=R.index)
    )


def buy_and_hold(R):
    """Portefeuille initialement équipondéré, sans rééquilibrage."""

    n = R.shape[1]
    w = np.ones(n) / n

    rets = []

    for t in range(len(R)):
        gross = float(w @ R.iloc[t].values)

        rets.append(gross)

        w = w * (1 + R.iloc[t].values) / (1 + gross)

    returns = pd.Series(rets, index=R.index)
    turnover = pd.Series(np.zeros(len(R)), index=R.index)

    return returns, turnover


# ------------------------------------------------------------- ALIGNEMENT

def align(*series):
    """Aligne plusieurs séries sur leurs dates communes."""

    common_index = series[0].index

    for s in series[1:]:
        common_index = common_index.intersection(s.index)

    return tuple(s.loc[common_index] for s in series)


# ------------------------------------------------------------- METRIQUES

def summary(returns, turnover, name="Strategy"):
    """Calcule les principales métriques de performance."""

    r = returns.dropna()
    t = turnover.reindex(r.index).dropna()

    if len(r) == 0:
        raise ValueError("Aucun rendement disponible.")

    wealth = (1 + r).cumprod()

    years = len(r) / TDAYS
    cagr = wealth.iloc[-1] ** (1 / years) - 1

    volatility = r.std() * np.sqrt(TDAYS)

    sharpe = (
        r.mean() / r.std() * np.sqrt(TDAYS)
        if r.std() != 0 else np.nan
    )

    downside = r[r < 0]
    downside_std = np.sqrt((downside ** 2).mean())

    sortino = (
        r.mean() / downside_std * np.sqrt(TDAYS)
        if downside_std != 0 else np.nan
    )

    drawdown = wealth / wealth.cummax() - 1
    max_dd = drawdown.min()

    annual_turnover = t.mean() * TDAYS

    return (
        f"{name:<15} | "
        f"CAGR {cagr:7.1%} | "
        f"Vol {volatility:6.1%} | "
        f"Sharpe {sharpe:5.2f} | "
        f"Sortino {sortino:5.2f} | "
        f"MaxDD {max_dd:6.1%} | "
        f"Turnover {annual_turnover:6.1f}/an"
    )
