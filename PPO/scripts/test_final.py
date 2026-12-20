import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
from stable_baselines3 import PPO
from common import *

data_all = load_splits()
data_vol = select_features(data_all, keep=("volatility",))
Ft_all, Rt = data_all["test"]
Ft_vol, _  = data_vol["test"]

KW1 = dict(cost=0.001, smooth=0.9, kappa=0.002, lam=2.0)
KW2 = dict(cost=0.001, smooth=0.9, kappa=0.002, lam=10.0)

def evaluer(prefixe, F, KW):
    rets, rows = [], []
    for s in range(5):
        m = PPO.load(MODELS / f"{prefixe}_seed{s}")
        x, t = run_backtest(m, F, Rt, **KW)
        rets.append(x)
        rows.append(dict(Rdt=x.mean()*252, Vol=x.std()*np.sqrt(252), Sharpe=sharpe(x),
                         Sortino=sortino(x), MaxDD=max_dd(x), Turnover=t.mean()))
    return pd.DataFrame(rows), rets

res1, r1 = evaluer("ppo_v2", Ft_all, KW1)
res2, r2 = evaluer("ppo_vol_lam10", Ft_vol, KW2)
ew, ew_t = equal_weight(Rt)
bh, bh_t = buy_and_hold(Rt)

print("=== TEST 2000-2026 (moyenne ± écart-type sur 5 seeds) ===")
for nom, df in [("Essai 1 (60 feat)", res1), ("Essai 2 (vol 20)", res2)]:
    print(f"{nom:18s} | Rdt {df.Rdt.mean():6.1%} | Sharpe {df.Sharpe.mean():.2f} ± {df.Sharpe.std():.2f} "
          f"| Sortino {df.Sortino.mean():.2f} | MaxDD {df.MaxDD.mean():6.1%} ± {df.MaxDD.std():.3f} "
          f"| Turnover {df.Turnover.mean():.3f}")
print(summary(ew, ew_t, name="Equal-weight"))
print(summary(bh, bh_t, name="Buy-and-hold"))

periodes = {"2000-2002 (bulle)": ("2000-01-01", "2002-12-31"),
            "2007-2009 (crise)": ("2007-10-01", "2009-03-31"),
            "2020 (Covid)":      ("2020-02-01", "2020-04-30"),
            "2022 (inflation)":  ("2022-01-01", "2022-12-31")}
print("\n=== RENDEMENT CUMULÉ PAR SOUS-PÉRIODE ===")
for nom, (a, b) in periodes.items():
    cum = lambda x: (1 + x.loc[a:b]).prod() - 1
    ppo = np.mean([cum(x) for x in r2])
    print(f"{nom:20s} | PPO essai 2 {ppo:7.1%} | Equal-weight {cum(ew):7.1%} | Buy-and-hold {cum(bh):7.1%}")

res1.to_csv(RESULTS / "test_essai1.csv"); res2.to_csv(RESULTS / "test_essai2.csv")