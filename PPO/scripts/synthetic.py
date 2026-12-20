import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from common import *

# ---------------- Paramètres du test (à modifier pour les paliers suivants)
SIGNAL = 0.004      # rendement espéré supplémentaire du bon secteur (réaliste : 0.001)
COST   = 0.0        # frais (réaliste : 0.001)
STEPS  = 500_000
SEED   = 0

rng = np.random.default_rng(0)
T, N = 6000, 10
dates = pd.bdate_range("2000-01-03", periods=T)

# ---------------- Régime caché (0 = calme, 1 = crise), persistant
reg = np.zeros(T, dtype=int)
for t in range(1, T):
    p_stay = 0.98 if reg[t-1] == 0 else 0.95
    reg[t] = reg[t-1] if rng.random() < p_stay else 1 - reg[t-1]

# ---------------- Rendements : régime 0 -> secteur 0 gagne ; régime 1 -> secteur 9 gagne
mu = np.zeros((T, N))
mu[reg == 0, 0] = SIGNAL
mu[reg == 1, 9] = SIGNAL
sig = np.where(reg == 1, 0.02, 0.008)[:, None]
R = pd.DataFrame(mu + sig * rng.standard_normal((T, N)), index=dates,
                 columns=[f"S{i}" for i in range(N)])

# ---------------- Features : régime de la veille (observable) + 5 bruits
# Le régime est centré (-1 / +1) pour une meilleure échelle d'entrée
regime_veille = np.roll(reg, 1) * 2 - 1
feat = np.column_stack([regime_veille, rng.standard_normal((T, 5))])
F = pd.DataFrame(feat, index=dates, columns=[f"f{i}" for i in range(6)])

# ---------------- Découpage chronologique
split = 4500
Ftr, Rtr = F.iloc[:split], R.iloc[:split]
Fte, Rte = F.iloc[split:], R.iloc[split:]

# ---------------- Entraînement
env = VecNormalize(DummyVecEnv([lambda: PortfolioEnv(Ftr, Rtr, cost=COST)]),
                   norm_obs=False, norm_reward=True)
model = PPO("MlpPolicy", env, seed=SEED, verbose=0, ent_coef=0.01)
model.learn(total_timesteps=STEPS)

# ---------------- Évaluation sur la partie test (jamais vue)
print(summary(*run_backtest(model, Fte, Rte, cost=COST), name="PPO synthétique"))
print(summary(*equal_weight(Rte, cost=COST), name="Equal-weight"))

# ---------------- Référence : stratégie "oracle" qui connaît la règle
w_or = np.where(regime_veille[split:, None] < 0,
                np.eye(N)[0], np.eye(N)[9])           # régime hier = 0 -> S0, sinon S9
x_or = pd.Series((w_or * Rte.values).sum(axis=1), index=Rte.index)
print(summary(x_or, name="Oracle (règle)"))