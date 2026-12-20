import sys
from pathlib import Path
from common import load_splits, RESULTS, MODELS   # garde select_features dans eval_test.py

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from common import load_splits, select_features, RESULTS
from env_cash import PortfolioCashEnv, full_metrics

SEEDS = [0, 1, 2]
STEPS = 300_000
LAM = 10.0
ALLOW_CASH = False  # Mets True pour A3_vol_lam10_cash
KW_BASE = dict(cost=0.001, smooth=0.9, kappa=0.002)


def main():
    exp_name = "A3_vol_lam10_cash_TEST" if ALLOW_CASH else "A2_vol_lam10_nocash_TEST"
    data = select_features(load_splits(), keep=("volatility",))
    Ftr, Rtr = data["train"]
    Fte, Rte = data["test"]

    seed_rows = []
    for seed in SEEDS:
        env = VecNormalize(
            DummyVecEnv([lambda: PortfolioCashEnv(Ftr, Rtr, lam=LAM, allow_cash=ALLOW_CASH, **KW_BASE)]),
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
                
        model.save(MODELS / f"{exp_name.lower()}_s{seed}")   # ligne ajoutée

        eval_env = PortfolioCashEnv(Fte, Rte, random_start=False, lam=LAM, allow_cash=ALLOW_CASH, **KW_BASE)
        obs, _ = eval_env.reset()
        rets, turns, cashes, done = [], [], [], False
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, _, _, done, info = eval_env.step(act)
            rets.append(info["net_ret"])
            turns.append(info["turnover"])
            cashes.append(info["cash_weight"])

        s_ret = pd.Series(rets, index=Rte.index[:len(rets)])
        s_trn = pd.Series(turns, index=Rte.index[:len(turns)])
        m = full_metrics(s_ret, s_trn, name=f"{exp_name}_s{seed}")
        m["seed"] = seed
        m["Cash_moy"] = float(np.mean(cashes))
        seed_rows.append(m)

    df_out = pd.DataFrame(seed_rows)
    out_path = RESULTS / f"{exp_name.lower()}.csv"
    df_out.to_csv(out_path, index=False)
    print("\n=== RÉSULTATS TEST (2000-2026) PAR SEED ===")
    print(df_out[["seed", "Sharpe", "CAGR", "MaxDD", "Turnover_an", "Cash_moy"]].to_string(index=False))
    print("\n=== MOYENNE TEST (2000-2026) ===")
    print(df_out[["Sharpe", "CAGR", "MaxDD", "Turnover_an", "Cash_moy"]].mean().to_frame("Moyenne").T.to_string(index=False))
    print(f"\nSauvegardé dans : {out_path}")


if __name__ == "__main__":
    main()