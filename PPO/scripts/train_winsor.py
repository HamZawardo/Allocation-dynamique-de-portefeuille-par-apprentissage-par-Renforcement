"""PPO + ACP 85 % : base initiale vs base winsorisée (MAD). VALIDATION UNIQUEMENT.
Même protocole des deux côtés. Durée : environ 45 min.

python scripts/train_winsor.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from sklearn.preprocessing import StandardScaler
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from common import DATA, RESULTS, MODELS
from env_cash import PortfolioCashEnv, full_metrics
from pca_utils import apply_pca_to_splits

SEEDS = [0, 1, 2]
STEPS = 300_000
LAM = 10.0
KW = dict(cost=0.001, smooth=0.9, kappa=0.002)
VARIANTES = [("pca85_orig", "features.csv"), ("pca85_winsor", "features_winsor.csv")]


def charger(fichier):
    """Même logique que load_splits : normalisation ajustée sur le train seul.
    Les rendements viennent toujours de returns.csv, jamais modifiés."""
    f = pd.read_csv(DATA / fichier, parse_dates=["Dates"], index_col="Dates")
    r = pd.read_csv(DATA / "returns.csv", parse_dates=["Dates"], index_col="Dates")
    assert (f.index == r.index).all() and f.notna().all().all()
    sc = StandardScaler().fit(f.loc[:"1989"])
    F = pd.DataFrame(sc.transform(f), index=f.index, columns=f.columns)
    return (F.loc[:"1989"], r.loc[:"1989"], F.loc["1990":"1999"], r.loc["1990":"1999"],
            F.loc["2000":])


lignes = []
for nom, fichier in VARIANTES:
    Ftr, Rtr, Fv, Rv, Fte = charger(fichier)
    Ftr, Fv, _, _ = apply_pca_to_splits(Ftr, Fv, Fte, n_components=0.85)

    par_seed = []
    for seed in SEEDS:
        env = VecNormalize(
            DummyVecEnv([lambda: PortfolioCashEnv(Ftr, Rtr, lam=LAM, allow_cash=False, **KW)]),
            norm_obs=False, norm_reward=True)
        model = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=2048, batch_size=64,
                    n_epochs=10, gamma=0.99, clip_range=0.2, ent_coef=0.005,
                    seed=seed, verbose=0)
        model.learn(total_timesteps=STEPS)
        model.save(MODELS / f"ppo_{nom}_lam10_s{seed}")

        ev = PortfolioCashEnv(Fv, Rv, random_start=False, lam=LAM, allow_cash=False, **KW)
        obs, _ = ev.reset()
        r, t, done = [], [], False
        while not done:
            obs, _, _, done, info = ev.step(model.predict(obs, deterministic=True)[0])
            r.append(info["net_ret"]); t.append(info["turnover"])
        idx = Rv.index[:len(r)]
        par_seed.append(full_metrics(pd.Series(r, index=idx), pd.Series(t, index=idx), name=nom))
        print(f"{nom} seed {seed} | Sharpe {par_seed[-1]['Sharpe']:.2f}", flush=True)

    df = pd.DataFrame(par_seed)
    lignes.append({"Variante": nom, "n_features": Ftr.shape[1],
                   "Sharpe_val": f"{df.Sharpe.mean():.2f} ± {df.Sharpe.std():.2f}",
                   "CAGR_val": f"{df.CAGR.mean():.1%}", "MaxDD_val": f"{df.MaxDD.mean():.1%}",
                   "Turnover_an": f"{df.Turnover_an.mean():.1f}"})

res = pd.DataFrame(lignes)
print("\n=== VALIDATION 1990-1999 (references : equal-weight 1,28 ; PPO volatilite 1,22) ===")
print(res.to_string(index=False))
res.to_csv(RESULTS / "winsor_val.csv", index=False)