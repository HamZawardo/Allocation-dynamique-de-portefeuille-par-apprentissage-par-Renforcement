"""Données : réutilise load_splits() d'origine (StandardScaler ajusté sur 1926-1989 seulement)."""
from __future__ import annotations
from functools import lru_cache
import pandas as pd
from . import config  # noqa: F401  (ajoute src/ au sys.path)
from common import load_splits, select_features
from .config import AgentSpec, DATA_DIR


@lru_cache(maxsize=1)
def _all_splits():
    return load_splits()


@lru_cache(maxsize=1)
def _raw_splits():
    """Mêmes coupures que load_splits(), mais SANS StandardScaler (features brutes)."""
    f = pd.read_csv(DATA_DIR / "features.csv", parse_dates=["Dates"], index_col="Dates")
    r = pd.read_csv(DATA_DIR / "returns.csv", parse_dates=["Dates"], index_col="Dates")
    assert (f.index == r.index).all() and f.notna().all().all()
    cut = {"train": (None, "1989"), "val": ("1990", "1999"), "test": ("2000", None)}
    return {k: (f.loc[a:b], r.loc[a:b]) for k, (a, b) in cut.items()}


@lru_cache(maxsize=8)
def _splits_for(feature_prefixes: tuple | None, scale: bool = True, clip: float | None = None):
    data = _all_splits() if scale else _raw_splits()
    if clip is not None:   # même écrêtage que le load_splits(clip=...) du SAC
        data = {k: (F.clip(-clip, clip), R) for k, (F, R) in data.items()}
    return select_features(data, keep=feature_prefixes) if feature_prefixes else data


def get_period(spec: AgentSpec, period: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(features normalisées, rendements) d'une période : 'train' | 'val' | 'test'."""
    return _splits_for(spec.feature_prefixes, spec.scale_features, spec.clip)[period]


def get_returns(period: str) -> pd.DataFrame:
    return _all_splits()[period][1]
