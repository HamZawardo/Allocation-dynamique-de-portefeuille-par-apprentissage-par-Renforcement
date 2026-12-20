import sys
from pathlib import Path
from common import load_splits, RESULTS, MODELS   

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from common import load_splits, RESULTS
from env_cash import PortfolioCashEnv, full_metrics
from pca_utils import apply_pca_to_splits

SEEDS = [0, 1, 2]
STEPS = 300_000
LAM = 10.0
ALLOW_CASH = False
KW_BASE = dict(cost=0.001, smooth=0.9, kappa=0.002)


def main():
    data_all = load_splits()
    Ftr_0, Rtr = data_all["train"]
    Fv_0, _ = data_all["val"]
    Fte_0, Rte = data_all["test"]

    Ftr, _, Fte, _ = apply_pca_to_splits(Ftr_0, Fv_0, Fte_0, n_components=0.85)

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
                
        model.save(MODELS / f"ppo_pca85_lam10_s{seed}")   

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
        m = full_metrics(s_ret, s_trn, name=f"PCA85_TEST_s{seed}")
        m["seed"] = seed
        m["n_features"] = Ftr.shape[1]
        m["Cash_moy"] = float(np.mean(cashes))
        seed_rows.append(m)

    df_out = pd.DataFrame(seed_rows)
    out_path = RESULTS / "pca85_lam10_nocash_test.csv"
    df_out.to_csv(out_path, index=False)
    print("\n=== RÉSULTATS TEST PCA 85% (2000-2026) ===")
    print(df_out[["seed", "Sharpe", "CAGR", "MaxDD", "Turnover_an", "n_features"]].to_string(index=False))
    print("\n=== MOYENNE TEST PCA 85% ===")
    print(df_out[["Sharpe", "CAGR", "MaxDD", "Turnover_an"]].mean().to_frame("Moyenne").T.to_string(index=False))


if __name__ == "__main__":
    main()