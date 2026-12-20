SAC
Installation : pip install -r requirements.txt   (Python 3.11)

Code d'origine (SAC v5 : sans lissage, softmax(5 x action), poids plafonnés à 30 %, 60 variables, 1 seed)
  sac_v5.py          entraînement
  portfolio_env.py   environnement et données
  predict.py         prédiction de poids à partir de variables brutes (modèle, scaler et colonnes dans models\)
Remarque : ce modèle trade environ 120 fois par an (Sharpe 0,55 en validation).

Variante "volatilité" au protocole de PPO (lissage 0,9, 20 variables, 100 000 pas, 3 seeds)
  python scripts\train_sac_vol.py          environ 25 min, modèles sac_vol_s09_seed0 à 2 dans models\
  python scripts\train_sac_vol.py test     mesure de durée uniquement
  Validation : Sharpe moyen 1,13, turnover environ 15 par an (results\sac_val.csv). Elle utilise src\common.py.

figures\ : figures de comparaison du SAC avec PPO et les références.
