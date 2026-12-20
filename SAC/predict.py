
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from stable_baselines3 import SAC


# --------------------------------------------------
# CHEMINS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"

MODEL_PATH = MODELS / "sac_portfolio_v5.zip"
SCALER_PATH = MODELS / "scaler.pkl"
FEATURES_PATH = MODELS / "feature_columns.json"
ASSETS_PATH = MODELS / "asset_columns.json"


# --------------------------------------------------
# PARAMÈTRES DU MODÈLE
# Identiques à ceux de l'entraînement
# --------------------------------------------------

TEMP = 5.0
MAX_W = 0.30
CLIP = 5.0

N_ASSETS = 10


# --------------------------------------------------
# PLAFONNEMENT DES POIDS
# Même logique que portfolio_env.py
# --------------------------------------------------

def cap_weights(w, max_w):

    w = w.copy()

    for _ in range(len(w)):

        over = w > max_w + 1e-12

        if not over.any():
            break

        excess = (w[over] - max_w).sum()

        w[over] = max_w

        free = ~over & (w < max_w)

        base = w[free] + 1e-12

        w[free] += excess * base / base.sum()

    return w


# --------------------------------------------------
# CHARGEMENT DU MODÈLE ET DU PRÉTRAITEMENT
# --------------------------------------------------

def load_predictor():

    # Chargement du modèle SAC
    model = SAC.load(str(MODEL_PATH))

    # Chargement du scaler
    scaler = joblib.load(SCALER_PATH)

    # Chargement de l'ordre des features
    with open(FEATURES_PATH, "r") as file:
        feature_columns = json.load(file)

    # Chargement de l'ordre des actifs
    with open(ASSETS_PATH, "r") as file:
        asset_columns = json.load(file)

    # Vérifications
    if len(asset_columns) != N_ASSETS:
        raise ValueError(
            "Le nombre de secteurs sauvegardés est incorrect."
        )

    if len(feature_columns) != scaler.n_features_in_:
        raise ValueError(
            "Le nombre de features ne correspond pas au scaler."
        )

    expected_obs = len(feature_columns) + len(asset_columns)

    if model.observation_space.shape != (expected_obs,):
        raise ValueError(
            "La dimension des observations ne correspond pas au modèle."
        )

    if model.action_space.shape != (N_ASSETS,):
        raise ValueError(
            "La dimension des actions ne correspond pas au modèle."
        )

    return (
        model,
        scaler,
        feature_columns,
        asset_columns
    )


# --------------------------------------------------
# PRÉDICTION DES ALLOCATIONS
# --------------------------------------------------

def predict_portfolio(
    raw_features,
    current_weights,
    predictor=None
):
    """
    Calcule les poids cibles recommandés par SAC.

    Paramètres
    ----------
    raw_features :
        Les features BRUTES d'une seule date.
        Peut être une Series ou un DataFrame d'une ligne.

    current_weights :
        Les 10 poids actuels du portefeuille.
        Ils doivent être dans le même ordre que returns.csv
        et leur somme doit être égale à 1.

    predictor :
        Tuple retourné par load_predictor().
        À charger une seule fois au démarrage de Streamlit.

    Retour
    ------
    pd.Series :
        Poids cibles par secteur.
    """

    # 1. Chargement du modèle si nécessaire
    if predictor is None:
        predictor = load_predictor()

    model, scaler, feature_columns, asset_columns = predictor

    # 2. Vérification du format des features
    if isinstance(raw_features, pd.Series):
        raw_features = raw_features.to_frame().T

    if not isinstance(raw_features, pd.DataFrame):
        raise TypeError(
            "Les features doivent être un Series ou DataFrame."
        )

    if len(raw_features) != 1:
        raise ValueError(
            "Une seule observation est attendue."
        )

    # 3. Vérification des colonnes
    missing = [
        col for col in feature_columns
        if col not in raw_features.columns
    ]

    if missing:
        raise ValueError(
            f"Features manquantes : {missing}"
        )

    # Respect de l'ordre exact utilisé à l'entraînement
    X = raw_features[feature_columns].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(X).all():
        raise ValueError(
            "Les features contiennent des valeurs non finies."
        )

    # 4. Standardisation avec le scaler de l'entraînement
    X_scaled = scaler.transform(X)

    # 5. Même clipping que pendant l'entraînement
    X_scaled = np.clip(
        X_scaled,
        -CLIP,
        CLIP
    )

    # 6. Vérification des poids actuels
    w = np.asarray(
        current_weights,
        dtype=np.float32
    ).reshape(-1)

    if len(w) != len(asset_columns):
        raise ValueError(
            f"Il faut fournir exactement {len(asset_columns)} poids."
        )

    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError(
            "Les poids doivent être finis et non négatifs."
        )

    if not np.isclose(w.sum(), 1.0, atol=1e-5):
        raise ValueError(
            "La somme des poids actuels doit être égale à 1."
        )

    # 7. Construction de l'observation
    # 60 features standardisées + 10 poids actuels
    obs = np.concatenate([
        X_scaled[0].astype(np.float32),
        w
    ])

    # Vérification de la dimension
    if obs.shape != model.observation_space.shape:
        raise ValueError(
            f"Observation incorrecte : {obs.shape}"
        )

    # 8. Prédiction déterministe de SAC
    action, _ = model.predict(
        obs,
        deterministic=True
    )

    # 9. Transformation action -> poids cibles
    scores = TEMP * np.asarray(
        action,
        dtype=np.float64
    )

    exp_scores = np.exp(
        scores - scores.max()
    )

    target_weights = exp_scores / exp_scores.sum()

    # 10. Plafonnement à 30 % par actif
    target_weights = cap_weights(
        target_weights,
        MAX_W
    )

    # 11. Vérification finale
    if not np.isclose(target_weights.sum(), 1.0):
        raise ValueError(
            "La somme des poids cibles n'est pas égale à 1."
        )

    if (target_weights > MAX_W + 1e-8).any():
        raise ValueError(
            "Le plafond de poids a été dépassé."
        )

    # 12. Résultat
    return pd.Series(
        target_weights,
        index=asset_columns,
        name="Poids cible"
    )
