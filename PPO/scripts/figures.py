import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from common import *
from benchmarks import run_strategy, min_var, hrp

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

KW1 = dict(cost=0.001, smooth=0.9, kappa=0.002, lam=2.0)
KW2 = dict(cost=0.001, smooth=0.9, kappa=0.002, lam=10.0)
SPLITS = {"val":  ("1990-01-01", "1999-12-31", "Validation 1990-1999"),
          "test": ("2000-01-01", "2026-12-31", "Test 2000-2026")}
COL = {"PPO essai 1": "#9ecae1", "PPO essai 2": "#08519c", "Equal-weight": "#e6550d",
       "Buy-and-hold": "#31a354", "Min-variance": "#756bb1", "HRP": "#d62728"}
NAMES = list(COL)

data_all = load_splits()
data_vol = select_features(data_all, keep=("volatility",))
R_full = pd.read_csv(DATA / "returns.csv", parse_dates=["Dates"], index_col="Dates")

# ------------------------------------------------------------ Calculs
def ppo_runs(prefixe, F, R, KW):
    out = []
    for s in range(5):
        m = PPO.load(MODELS / f"{prefixe}_seed{s}")
        out.append(run_backtest(m, F, R, **KW))
    return out

def agg(runs):
    return dict(ret=pd.concat([x for x, _ in runs], axis=1).mean(axis=1),
                turn=pd.concat([t for _, t in runs], axis=1).mean(axis=1),
                sharpes=[sharpe(x) for x, _ in runs],
                maxdds=[max_dd(x) for x, _ in runs])

def build(split):
    a, b, _ = SPLITS[split]
    F_all, R = data_all[split]
    F_vol, _ = data_vol[split]
    res = {"PPO essai 1": agg(ppo_runs("ppo_v2", F_all, R, KW1)),
           "PPO essai 2": agg(ppo_runs("ppo_vol_lam10", F_vol, R, KW2))}
    for name, fn in [("Equal-weight", equal_weight), ("Buy-and-hold", buy_and_hold)]:
        x, t = fn(R); res[name] = dict(ret=x, turn=t)
    for name, f in [("Min-variance", min_var), ("HRP", hrp)]:
        x, t = run_strategy(R_full, a, b, f); res[name] = dict(ret=x, turn=t)
    return res

print("Calcul des stratégies (validation et test)...")
RES = {s: build(s) for s in SPLITS}

def poids(model, F, R, KW):
    env = PortfolioEnv(F, R, random_start=False, **KW)
    obs, _ = env.reset(); W, done = [], False
    while not done:
        a = model.predict(obs, deterministic=True)[0]
        obs, _, _, done, _ = env.step(a); W.append(env.w.copy())
    return pd.DataFrame(W, index=R.index[:len(W)], columns=R.columns)

def sauver(fig, nom):
    fig.tight_layout(); fig.savefig(FIG / nom, dpi=150); plt.close(fig)
    print("  ->", nom)

# ---------------------------------------- Fig 1 : aperçu des données
eq = (1 + R_full.mean(axis=1)).cumprod()
vol = R_full.mean(axis=1).rolling(60).std() * np.sqrt(252)
fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
ax[0].semilogy(eq.index, eq.values, color="#444")
ax[0].set_title("Indice equal-weight des 10 secteurs (base 1, échelle log)")
ax[1].plot(vol.index, vol.values, color="#c44")
ax[1].set_title("Volatilité annualisée (fenêtre 60 jours)")
for a_ in ax:
    a_.axvspan(pd.Timestamp("1926-01-01"), pd.Timestamp("1989-12-31"), color="#4c78a8", alpha=0.08)
    a_.axvspan(pd.Timestamp("1990-01-01"), pd.Timestamp("1999-12-31"), color="#f58518", alpha=0.18)
    a_.axvspan(pd.Timestamp("2000-01-01"), R_full.index[-1], color="#54a24b", alpha=0.10)
ax[0].text(pd.Timestamp("1955-01-01"), eq.max() * 0.3, "TRAIN", ha="center", fontsize=12)
ax[0].text(pd.Timestamp("1995-01-01"), eq.max() * 0.3, "VAL", ha="center", fontsize=12)
ax[0].text(pd.Timestamp("2013-01-01"), eq.max() * 0.3, "TEST", ha="center", fontsize=12)
sauver(fig, "fig1_donnees_et_decoupage.png")

# --------------------------- Fig 2 et 3 : richesse cumulée et relative
for split, (_, _, titre) in SPLITS.items():
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    W = {n: (1 + RES[split][n]["ret"]).cumprod() for n in NAMES}
    for n in NAMES:
        ax[0].plot(W[n].index, W[n].values, label=n, color=COL[n], lw=2 if n == "PPO essai 2" else 1.2)
    ax[0].set_title(f"Richesse cumulée, base 1 ({titre})"); ax[0].set_yscale("log"); ax[0].legend()
    ref = W["Equal-weight"]
    for n in NAMES:
        rel = (W[n] / ref).dropna()
        ax[1].plot(rel.index, rel.values, label=n, color=COL[n], lw=2 if n == "PPO essai 2" else 1.2)
    ax[1].axhline(1, color="k", lw=0.8, ls="--")
    ax[1].set_title("Richesse relative à equal-weight (au-dessus de 1 : mieux)")
    sauver(fig, f"fig2_richesse_{split}.png")

# --------------------------------------------- Fig 4 : drawdowns (test)
fig, ax = plt.subplots(figsize=(12, 5))
for n in ["PPO essai 2", "Equal-weight", "Buy-and-hold", "HRP"]:
    c = (1 + RES["test"][n]["ret"]).cumprod()
    ax.plot(c.index, (c / c.cummax() - 1).values, label=n, color=COL[n], lw=1.4)
ax.set_title("Drawdown, Test 2000-2026"); ax.legend(); ax.set_ylabel("Perte depuis le dernier sommet")
sauver(fig, "fig3_drawdown_test.png")

# ---------------------------------- Fig 5 : Sharpe avec dispersion seeds
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, split in zip(axes, ["val", "test"]):
    vals, errs = [], []
    for n in NAMES:
        d = RES[split][n]
        if "sharpes" in d:
            vals.append(np.mean(d["sharpes"])); errs.append(np.std(d["sharpes"], ddof=1))
        else:
            vals.append(sharpe(d["ret"])); errs.append(0)
    ax.bar(NAMES, vals, yerr=errs, capsize=4, color=[COL[n] for n in NAMES])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_title(f"Sharpe, {SPLITS[split][2]} (barres : écart-type entre seeds)")
    ax.tick_params(axis="x", rotation=30)
sauver(fig, "fig4_sharpe.png")

# ---------------------------------------- Fig 6 : MaxDD et turnover (test)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
mdd = [np.mean(RES["test"][n]["maxdds"]) if "maxdds" in RES["test"][n]
       else max_dd(RES["test"][n]["ret"]) for n in NAMES]
trn = [RES["test"][n]["turn"].mean() for n in NAMES]
ax[0].bar(NAMES, [m * 100 for m in mdd], color=[COL[n] for n in NAMES])
ax[0].set_title("Drawdown maximal (%), Test"); ax[0].tick_params(axis="x", rotation=30)
ax[1].bar(NAMES, trn, color=[COL[n] for n in NAMES])
ax[1].set_title("Turnover moyen par jour, Test"); ax[1].tick_params(axis="x", rotation=30)
sauver(fig, "fig5_drawdown_turnover.png")

# ------------------------------------- Fig 7 : crises (rendement cumulé)
periodes = {"2000-2002": ("2000-01-01", "2002-12-31"), "2007-2009": ("2007-10-01", "2009-03-31"),
            "Covid 2020": ("2020-02-01", "2020-04-30"), "2022": ("2022-01-01", "2022-12-31")}
noms = ["PPO essai 2", "Equal-weight", "Buy-and-hold", "Min-variance", "HRP"]
fig, ax = plt.subplots(figsize=(12, 5)); w = 0.16
for i, n in enumerate(noms):
    v = [((1 + RES["test"][n]["ret"].loc[a:b]).prod() - 1) * 100 for a, b in periodes.values()]
    ax.bar(np.arange(len(periodes)) + i * w, v, w, label=n, color=COL[n])
ax.set_xticks(np.arange(len(periodes)) + 2 * w); ax.set_xticklabels(periodes.keys())
ax.axhline(0, color="k", lw=0.8); ax.set_ylabel("Rendement cumulé (%)"); ax.legend()
ax.set_title("Performance pendant les crises (Test)")
sauver(fig, "fig6_crises.png")

# ----------------------- Fig 8 : poids de l'agent (seed 0) vs volatilité
Fv_, Rt_ = data_vol["test"]
W = poids(PPO.load(MODELS / "ppo_vol_lam10_seed0"), Fv_, Rt_, KW2)
volm = Rt_.mean(axis=1).rolling(20).std() * np.sqrt(252)
fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
ax[0].stackplot(W.index, W.values.T, labels=W.columns)
ax[0].set_ylim(0, 1); ax[0].legend(ncol=5, fontsize=8, loc="upper center")
ax[0].set_title("Poids de l'agent PPO essai 2 (seed 0), Test")
ax[1].plot(volm.index, volm.values, color="#c44"); ax[1].set_title("Volatilité du marché (20 jours)")
sauver(fig, "fig7_poids_agent.png")

print("\nTerminé. Figures dans :", FIG)
