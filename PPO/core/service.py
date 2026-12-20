"""Façade utilisée par l'interface : exécutions mises en cache, métriques, références."""
from __future__ import annotations
from functools import lru_cache
import pandas as pd
from .agents import load_agent
from .config import AGENTS, DATA_DIR
from .data import get_period, get_returns
from .engine import Simulation, SimulationResult
from .metrics import performance_summary
from common import equal_weight, buy_and_hold
from benchmarks import run_strategy, min_var, hrp

REF_EW, REF_BH, REF_MV, REF_HRP = "Équipondéré", "Buy-and-hold", "Variance minimale", "HRP"


def new_simulation(key: str, seed: int, period: str, start=None, end=None) -> Simulation:
    """Simulation pas à pas. start/end (dates) découpent la période ; la simulation
    repart alors de 1/N à la date de début (le résultat diffère donc de la trajectoire complète)."""
    spec = AGENTS[key]
    F, R = get_period(spec, period)
    if start is not None or end is not None:
        F, R = F.loc[start:end], R.loc[start:end]
    return Simulation(load_agent(key, seed), F, R)


@lru_cache(maxsize=64)
def run_agent(key: str, seed: int, period: str) -> SimulationResult:
    return new_simulation(key, seed, period).run_all()


def get_portfolio_metrics(key: str, period: str, seeds: tuple | None = None) -> pd.DataFrame:
    """Une ligne par seed + ligne 'Moyenne' (même agrégation que les scripts d'origine)."""
    seeds = seeds or AGENTS[key].seeds
    rows = {}
    for s in seeds:
        res = run_agent(key, s, period)
        rows[f"seed {s}"] = performance_summary(res.returns, res.turnover)
    df = pd.DataFrame(rows).T
    df.loc["Moyenne"] = df.mean()
    return df


@lru_cache(maxsize=16)
def benchmarks_between(start: str, end: str, cost: float = 0.001) -> dict[str, tuple[pd.Series, pd.Series]]:
    """Les 4 références, toutes parties de 1/N à la date de début.
    Variance minimale et HRP : fenêtre de 252 jours, rééquilibrage tous les 21 jours (src/benchmarks.py)."""
    R_full = pd.read_csv(DATA_DIR / "returns.csv", parse_dates=["Dates"], index_col="Dates")
    R = R_full.loc[start:end]
    return {REF_EW: equal_weight(R, cost=cost),
            REF_BH: buy_and_hold(R),
            REF_MV: run_strategy(R_full, R.index[0], R.index[-1], min_var),
            REF_HRP: run_strategy(R_full, R.index[0], R.index[-1], hrp)}


def get_benchmarks(period: str, cost: float = 0.001) -> dict[str, tuple[pd.Series, pd.Series]]:
    R = get_returns(period)
    return benchmarks_between(str(R.index[0]), str(R.index[-1]), cost)
