import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from common import *

SEEDS = [0, 1, 2, 3, 4]
STEPS = 200_000
KW = dict(cost=0.001, smooth=0.9, kappa=0.002, lam=2.0)

data = load_splits()
Ftr, Rtr = data["train"]
Fv, Rv = data["val"]

rows = []
for seed in SEEDS:
    env = VecNormalize(DummyVecEnv([lambda: PortfolioEnv(Ftr, Rtr, **KW)]),
                       norm_obs=False, norm_reward=True)
    model = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=2048, batch_size=64,
                n_epochs=10, gamma=0.99, clip_range=0.2, ent_coef=0.0,
                seed=seed, verbose=0)
    model.learn(total_timesteps=STEPS)
    model.save(MODELS / f"ppo_v2_seed{seed}")

    x, t = run_backtest(model, Fv, Rv, **KW)
    rows.append(dict(seed=seed, Rdt=x.mean()*252, Vol=x.std()*np.sqrt(252),
                     Sharpe=sharpe(x), Sortino=sortino(x),
                     MaxDD=max_dd(x), Turnover=t.mean()))
    print(f"seed {seed} terminée | Sharpe {rows[-1]['Sharpe']:.2f} | Turnover {rows[-1]['Turnover']:.3f}", flush=True)

df = pd.DataFrame(rows).set_index("seed")
print("\n=== PAR SEED (validation) ===")
print(df.round(3))
print("\n=== MOYENNE ± ÉCART-TYPE ===")
for c in df.columns:
    print(f"{c:9s} {df[c].mean():8.3f} ± {df[c].std():.3f}")

print("\n=== RÉFÉRENCES ===")
print(summary(*equal_weight(Rv), name="Equal-weight"))
print(summary(*buy_and_hold(Rv), name="Buy-and-hold"))
df.to_csv(RESULTS / "ppo_seeds_val.csv")