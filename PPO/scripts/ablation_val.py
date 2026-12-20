import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from common import load_splits, select_features, RESULTS
from env_cash import PortfolioCashEnv, full_metrics

SEEDS = [0, 1, 2]
STEPS = 300_000
KW_BASE = dict(cost=0.001, smooth=0.9, kappa=0.002)

EXPS = [
    ("A0_60f_lam2_nocash",   None,            2.0,  False),
    ("A1_vol_lam2_nocash",   ("volatility",), 2.0,  False),
    ("A2_vol_lam10_nocash",  ("volatility",), 10.0, False),
    ("A3_vol_lam10_cash",    ("volatility",), 10.0, True),
]

data_all = load_splits()
summary_rows = []

for exp_name, keep, lam, allow_cash in EXPS:
    data = select_features(data_all, keep=keep) if keep else data_all
    Ftr, Rtr = data["train"]
    Fv, Rv   = data["val"]

    seed_metrics = []
    for seed in SEEDS:
        env = VecNormalize(
            DummyVecEnv([lambda: PortfolioCashEnv(Ftr, Rtr, lam=lam, allow_cash=allow_cash, **KW_BASE)]),
            norm_obs=False,
            norm_reward=True,
        )
        model = PPO(
            "MlpPolicy", env,
            learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10,
            gamma=0.99, clip_range=0.2, ent_coef=0.005,
            seed=seed, verbose=0,
        )
        model.learn(total_timesteps=STEPS)

        eval_env = PortfolioCashEnv(Fv, Rv, random_start=False, lam=lam, allow_cash=allow_cash, **KW_BASE)
        obs, _ = eval_env.reset()
        rets, turns, cashes, done = [], [], [], False
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, _, _, done, info = eval_env.step(act)
            rets.append(info["net_ret"])
            turns.append(info["turnover"])
            cashes.append(info["cash_weight"])

        s_ret = pd.Series(rets, index=Rv.index[:len(rets)])
        s_trn = pd.Series(turns, index=Rv.index[:len(turns)])
        m = full_metrics(s_ret, s_trn, name=exp_name)
        m["Cash_moy"] = float(np.mean(cashes))
        seed_metrics.append(m)

    df_s = pd.DataFrame(seed_metrics)
    summary_rows.append({
        "Expérience": exp_name,
        "Sharpe_val": f"{df_s['Sharpe'].mean():.2f} ± {df_s['Sharpe'].std():.2f}",
        "CAGR_val": f"{df_s['CAGR'].mean():.1%}",
        "MaxDD_val": f"{df_s['MaxDD'].mean():.1%}",
        "Turn_an": f"{df_s['Turnover_an'].mean():.2f}",
        "Cash_moy": f"{df_s['Cash_moy'].mean():.1%}",
    })
    print(f"Fini {exp_name} -> Sharpe val moyen: {df_s['Sharpe'].mean():.2f}")

df_res = pd.DataFrame(summary_rows)
print("\n=== RÉSULTATS ABLATION (VALIDATION 1990-1999) ===")
print(df_res.to_string(index=False))
df_res.to_csv(RESULTS / "ablation_val.csv", index=False)