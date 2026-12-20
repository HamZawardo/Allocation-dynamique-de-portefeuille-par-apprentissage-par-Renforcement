import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf
from common import summary, DATA, RESULTS

COST, LOOKBACK, REBAL = 0.001, 252, 21

# ------------------------------------------------ Min-variance (long-only)
def min_var(window):
    cov = LedoitWolf().fit(window.values).covariance_
    n = cov.shape[0]
    res = minimize(lambda w: w @ cov @ w, np.ones(n) / n,
                   jac=lambda w: 2 * cov @ w,
                   bounds=[(0, 1)] * n,
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                   method="SLSQP")
    w = np.clip(res.x, 0, None)
    return w / w.sum()

# ------------------------------------------------------------------- HRP
def hrp(window):
    cov = np.cov(window.values, rowvar=False)
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    dist = np.sqrt(np.clip((1 - corr) / 2, 0, None))
    np.fill_diagonal(dist, 0)
    order = list(leaves_list(linkage(squareform(dist, checks=False), "single")))

    w = pd.Series(1.0, index=order)
    clusters = [order]
    while clusters:
        new = []
        for c in clusters:
            if len(c) < 2:
                continue
            h = len(c) // 2
            c1, c2 = c[:h], c[h:]
            def cvar(idx):
                sub = cov[np.ix_(idx, idx)]
                ivp = 1 / np.diag(sub); ivp /= ivp.sum()
                return ivp @ sub @ ivp
            v1, v2 = cvar(c1), cvar(c2)
            alpha = 1 - v1 / (v1 + v2)
            w[c1] *= alpha
            w[c2] *= 1 - alpha
            new += [c1, c2]
        clusters = new
    out = np.zeros(len(order))
    out[w.index.values] = w.values
    return out / out.sum()

# ------------------------------------------------------------- Backtest
def run_strategy(R, start, end, weight_fn):
    """R = rendements COMPLETS (pour la fenêtre de chauffe). Évalue sur [start, end]."""
    X, n = R.values, R.shape[1]
    i0 = R.index.get_indexer([R.loc[start:].index[0]])[0]
    i1 = R.index.get_indexer([R.loc[:end].index[-1]])[0]
    w = np.ones(n) / n
    rets, turns = [], []
    for t in range(i0, i1 + 1):
        if (t - i0) % REBAL == 0 and t >= LOOKBACK:
            target = weight_fn(R.iloc[t - LOOKBACK:t])       # passé seulement
        else:
            target = w
        turn = np.abs(target - w).sum()
        gross = target @ X[t]
        rets.append((1 - COST * turn) * (1 + gross) - 1)
        turns.append(turn)
        w = target * (1 + X[t]) / (1 + gross)
    idx = R.index[i0:i1 + 1]
    return pd.Series(rets, index=idx), pd.Series(turns, index=idx)

if __name__ == "__main__":
    R = pd.read_csv(DATA / "returns.csv", parse_dates=["Dates"], index_col="Dates")
    periodes = {"VALIDATION 1990-1999": ("1990-01-01", "1999-12-31"),
                "TEST 2000-2026":       ("2000-01-01", "2026-12-31")}
    for nom, (a, b) in periodes.items():
        print(f"\n=== {nom} ===")
        for name, fn in [("Min-variance", min_var), ("HRP", hrp)]:
            x, t = run_strategy(R, a, b, fn)
            print(summary(x, t, name=name))
            x.to_csv(RESULTS / f"bench_{name}_{a[:4]}.csv")