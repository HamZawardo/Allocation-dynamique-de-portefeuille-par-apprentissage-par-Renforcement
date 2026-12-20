import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from common import load_splits, RESULTS
from env_cash import PortfolioCashEnv, full_metrics
from pca_utils import apply_pca_to_splits

SEED = 0
STEPS = 50_000
LAM = 10.0
ALLOW_CASH = False
KW_BASE = dict(cost=0.001, smooth=0.9, kappa=0.002)


def run_one(name: str, Ftr, Rtr, Fv, Rv):
    env = VecNormalize(
        DummyVecEnv([lambda: PortfolioCashEnv(Ftr, Rtr, lam=LAM, allow_cash=ALLOW_CASH, **KW_BASE)]),
        norm_obs=False,
        norm_reward=True,
    )
    model = PPO(
        "MlpPolicy", env,
        learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10,
        gamma=0.99, clip_range=0.2, ent_coef=0.005,
        seed=SEED, verbose=0,
    )
    model.learn(total_timesteps=STEPS)

    eval_env = PortfolioCashEnv(Fv, Rv, random_start=False, lam=LAM, allow_cash=ALLOW_CASH, **KW_BASE)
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
    m = full_metrics(s_ret, s_trn, name=name)
    m["n_features"] = Ftr.shape[1]
    m["Cash_moy"] = float(np.mean(cashes))
    return m


def main():
    data_all = load_splits()
    Ftr_0, Rtr = data_all["train"]
    Fv_0, Rv = data_all["val"]
    Fte_0, _ = data_all["test"]

    row_no_pca = run_one("sans_pca_60f", Ftr_0, Rtr, Fv_0, Rv)

    Ftr_pca, Fv_pca, _, _ = apply_pca_to_splits(Ftr_0, Fv_0, Fte_0, n_components=0.85)
    row_pca = run_one("avec_pca_85", Ftr_pca, Rtr, Fv_pca, Rv)

    df_cmp = pd.DataFrame([row_no_pca, row_pca])
    out_csv = RESULTS / "cmp_pca_val.csv"
    df_cmp.to_csv(out_csv, index=False)
    print("\n=== COMPARATIF SANS ACP vs AVEC ACP (VAL 1990-1999) ===")
    print(df_cmp.to_string(index=False))


if __name__ == "__main__":
    main()