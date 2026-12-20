
from pathlib import Path

from stable_baselines3 import SAC

from portfolio_env import PortfolioEnv, load_splits


ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"

MODELS.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CHARGEMENT DES DONNÉES
# --------------------------------------------------

print("Chargement des données...")

data = load_splits()

F_train, R_train = data["train"]


# --------------------------------------------------
# CRÉATION DE L'ENVIRONNEMENT
# --------------------------------------------------

env = PortfolioEnv(
    F_train,
    R_train,
    cost=0.001,
    episode_len=252,
    random_start=True,
    kappa=0.005,
    smooth=0.0,
    lam=0.0,
    temp=5.0,
    max_w=0.30,
    reward_scale=100.0
)


# --------------------------------------------------
# CRÉATION DU MODÈLE SAC
# --------------------------------------------------

model = SAC(
    policy="MlpPolicy",
    env=env,
    learning_rate=3e-4,
    buffer_size=100_000,
    learning_starts=1_000,
    batch_size=256,
    tau=0.005,
    gamma=0.99,
    train_freq=1,
    gradient_steps=1,
    ent_coef="auto",
    verbose=1,
    seed=42
)


# --------------------------------------------------
# ENTRAÎNEMENT
# --------------------------------------------------

print("\nDébut de l'entraînement SAC V5...\n")

model.learn(total_timesteps=100_000)


# --------------------------------------------------
# SAUVEGARDE
# --------------------------------------------------

model_path = MODELS / "sac_portfolio_v5"

model.save(str(model_path))

print("\nEntraînement SAC V5 terminé !")
print("Modèle sauvegardé :", model_path)
