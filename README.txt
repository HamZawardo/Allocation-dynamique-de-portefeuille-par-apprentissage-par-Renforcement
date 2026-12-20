PROJET : ALLOCATION DYNAMIQUE DE PORTEFEUILLE PAR APPRENTISSAGE PAR RENFORCEMENT
=================================================================================

Trois algorithmes (PPO, A2C et SAC) répartissent chaque jour le capital entre 10 portefeuilles
sectoriels Fama-French (1926-2026). Ils sont comparés à quatre références : équipondéré,
buy-and-hold, variance minimale et HRP, avec 0,1 % de frais de transaction.

STRUCTURE DU DOSSIER
  PPO/   PPO (entraînement, évaluation, analyses) et application Streamlit comparant les trois algorithmes
  A2C/   modèle A2C fourni (checkpoint, configuration, métriques par seed)
  SAC/   SAC : code d'origine, variante "volatilité" au protocole de PPO, figures

## Documentation

Le dossier [`docs/`](docs/) contient le rapport complet du projet ainsi que la présentation.
Le rapport détaille la préparation des données, les méthodes (PPO, A2C, SAC) et les résultats obtenus : [rapport_allocation_rl.pdf](docs/rapport_allocation_rl.pdf).
La présentation résume l'approche et les principaux résultats : [Allocation_dynamique_de_Portefeuille.pdf](docs/Allocation_dynamique_de_Portefeuille.pdf).

INSTALLATION (Python 3.11), dans chaque dossier utilisé :
  pip install -r requirements.txt

LANCER L'APPLICATION (depuis le dossier PPO) :
  python -m streamlit run dashboard.py
 

PROTOCOLE
  Entraînement 1926-1989, validation 1990-1999, test 2000-2026.
  Normalisation ajustée sur l'entraînement ; variables décalées d'un jour (vérifié).
  Sharpe annualisé, sans taux sans risque.

RÉSULTATS EN VALIDATION (1990-1999), Sharpe
  PPO - Volatilité (20 variables)      1,27   moyenne de 5 seeds
  SAC - Volatilité (20 variables)      1,13   moyenne de 3 seeds (1,01 ; 1,21 ; 1,16)
  A2C - Optuna (60 variables)          1,35   moyenne des seeds 1 à 4

CONCLUSION
  Aucun des trois algorithmes ne surpasse nettement les références simples. L'A2C est très bon en
  validation pour quatre seeds sur cinq.

