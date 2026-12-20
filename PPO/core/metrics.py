"""Métriques : réutilise sharpe / sortino / max_dd d'origine (src/common.py), sans les modifier.

Note : le Sortino du projet est sqrt(252)*moyenne / écart-type des seuls rendements
négatifs (définition du projet, légèrement différente de la déviation downside classique).
"""
from __future__ import annotations
import numpy as np, pandas as pd
from . import config  # noqa: F401
from common import sharpe, sortino, max_dd


def performance_summary(rets: pd.Series, turns: pd.Series | None = None) -> dict:
    n = len(rets)
    out = {
        "Rdt_cumulé": float((1 + rets).prod() - 1),
        "CAGR": float((1 + rets).prod() ** (252.0 / max(n, 1)) - 1),
        "Rdt_ann": float(rets.mean() * 252),          # même définition que le README ("Rdt")
        "Vol": float(rets.std() * np.sqrt(252)),
        "Sharpe": float(sharpe(rets)),
        "Sortino": float(sortino(rets)),
        "MaxDD": float(max_dd(rets)),
    }
    if turns is not None:
        out["Turnover_j"] = float(turns.mean())
        out["Turnover_an"] = float(turns.mean() * 252)
    return out
