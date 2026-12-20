import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from stable_baselines3 import PPO
from common import *

data_all = load_splits()
data_vol = select_features(data_all, keep=("volatility",))
Fv_all, Rv = data_all["val"]
Fv_vol, _  = data_vol["val"]

KW1 = dict(cost=0.001, smooth=0.9, kappa=0.002, lam=2.0)    # essai 1
KW2 = dict(cost=0.001, smooth=0.9, kappa=0.002, lam=10.0)   # essai 2

def evaluer(prefixe, F, KW, seeds=range(5)):
    rows = []
    for s in seeds:
        m = PPO.load(MODELS / f"{prefixe}_seed{s}")
        x, t = run_backtest(m, F, Rv, **KW)
        rows.append(dict(Rdt=x.mean()*252, Sharpe=sharpe(x), Sortino=sortino(x),
                         MaxDD=max_dd(x), Turnover=t.mean()))
    return pd.DataFrame(rows)

res = {
    "Essai 1 (60 feat, lam=2)":  evaluer("ppo_v2", Fv_all, KW1),
    "Essai 2 (vol 20, lam=10)":  evaluer("ppo_vol_lam10", Fv_vol, KW2),
}

lignes = []
for nom, df in res.items():
    lignes.append({"Modèle": nom, "Rdt": df.Rdt.mean(),
                   "Sharpe": f"{df.Sharpe.mean():.2f} ± {df.Sharpe.std():.2f}",
                   "Sortino": df.Sortino.mean(), "MaxDD": df.MaxDD.mean(),
                   "Turnover": df.Turnover.mean()})
for nom, (x, t) in {"Equal-weight": equal_weight(Rv), "Buy-and-hold": buy_and_hold(Rv)}.items():
    lignes.append({"Modèle": nom, "Rdt": x.mean()*252, "Sharpe": f"{sharpe(x):.2f}",
                   "Sortino": sortino(x), "MaxDD": max_dd(x), "Turnover": t.mean()})

tab = pd.DataFrame(lignes).set_index("Modèle")
print("=== VALIDATION 1990-1999 ===")
print(tab.round(3).to_string())
tab.to_csv(RESULTS / "recap_validation.csv")