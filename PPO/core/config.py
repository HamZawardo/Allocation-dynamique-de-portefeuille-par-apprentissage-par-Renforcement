"""Configuration centrale : chemins, périodes, et description des agents.

Aucune logique de modèle ici. Pour ajouter A2C ou SAC, il suffit d'ajouter
un AgentSpec dans AGENTS (après inspection de leur environnement).
"""
from __future__ import annotations
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"

# Les modules d'origine (src/common.py) sont réutilisés tels quels.
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SECTORS = ["NoDur", "Durbl", "Manuf", "Enrgy", "HiTec", "Telcm", "Shops", "Hlth", "Utils", "Other"]

# Clés internes de load_splits() -> libellés affichés
PERIODS = {
    "train": "1926–1989 · entraînement (in-sample)",
    "val":   "1990–1999 · validation",
    "test":  "2000–2026 · test (hors échantillon)",
}


@dataclass(frozen=True)
class AgentSpec:
    key: str
    label: str
    algo: str                       # "PPO" | "A2C" | "SAC"
    prefix: str                     # fichiers : models/{prefix}_seed{k}.zip
    feature_prefixes: tuple | None  # None = 60 features ; sinon préfixes gardés
    cost: float
    smooth: float
    kappa: float
    lam: float
    seeds: tuple = (0, 1, 2, 3, 4)
    reference_test_csv: str | None = None   # résultats d'origine (test, par seed)
    scale_features: bool = True             # True = StandardScaler ajusté sur le train ; False = features brutes
    note: str = ""                          # remarque affichée dans l'application
    clip: float | None = None               # écrêtage des features normalisées à ±clip (SAC : 5)
    temp: float = 1.0                       # température du softmax : poids = softmax(temp * action)
    max_w: float | None = None              # plafond de poids par secteur (SAC : 0,30)
    full_period: bool = False               # True : rejoue tous les jours (n pas) ; False : n-1 pas (PPO)
    short: str = ""                         # nom court affiché dans les graphiques et tableaux

    @property
    def env_kwargs(self) -> dict:
        """Mêmes env_kw qu'à l'entraînement (exigé par run_backtest)."""
        return dict(cost=self.cost, smooth=self.smooth, kappa=self.kappa, lam=self.lam)


AGENTS: dict[str, AgentSpec] = {
    "PPO-E2": AgentSpec(
        key="PPO-E2", label="PPO · Volatilité (20 variables, λ = 10)", short="PPO – Volatilité",
        algo="PPO", prefix="ppo_vol_lam10", feature_prefixes=("volatility",),
        cost=0.001, smooth=0.9, kappa=0.002, lam=10.0,
        reference_test_csv="test_essai2.csv"),
    "PPO-E1": AgentSpec(
        key="PPO-E1", label="PPO · Toutes variables (60, λ = 2)", short="PPO – 60 variables",
        algo="PPO", prefix="ppo_v2", feature_prefixes=None,
        cost=0.001, smooth=0.9, kappa=0.002, lam=2.0,
        reference_test_csv="test_essai1.csv"),
    "A2C": AgentSpec(
        key="A2C", label="A2C · Hyperparamètres optimisés (Optuna, 60 variables brutes)", short="A2C – Optuna",
        algo="A2C", prefix="a2c_raw", feature_prefixes=None, scale_features=False,
        cost=0.001, smooth=0.5, kappa=0.0, lam=0.001, seeds=(0,), full_period=True,
        note="Features NON normalisées, lissage 0,5, pénalité de risque λ=0,001, récompense ×100, "
             "hyperparamètres choisis par Optuna. Un seul checkpoint (seed 0) disponible. "
             "kappa n'intervient pas à l'inférence."),
    "SAC": AgentSpec(
        key="SAC", label="SAC · Sans lissage (60 variables, poids plafonnés à 30 %)", short="SAC – Sans lissage",
        algo="SAC", prefix="sac_v5", feature_prefixes=None, scale_features=True, clip=5.0,
        cost=0.001, smooth=0.0, kappa=0.005, lam=0.0, temp=5.0, max_w=0.30, seeds=(42,), full_period=True,
        note="Action dans [-1, 1], poids = softmax(5 × action) puis plafonnés à 30 % par secteur ; "
             "aucun lissage ; features normalisées et écrêtées à ±5 ; un seul checkpoint (seed 42)."),
    "SAC-V": AgentSpec(
        key="SAC-V", label="SAC · Volatilité (20 variables, lissage 0,9, λ = 10)", short="SAC – Volatilité",
        algo="SAC", prefix="sac_vol_s09", feature_prefixes=("volatility",),
        cost=0.001, smooth=0.9, kappa=0.002, lam=10.0, seeds=(0, 1, 2),
        note="Même protocole que PPO essai 2 (environnement de src/common.py, mêmes réglages) ; "
             "100 000 pas, 3 seeds ; récompense ×100 à l'entraînement."),
}
