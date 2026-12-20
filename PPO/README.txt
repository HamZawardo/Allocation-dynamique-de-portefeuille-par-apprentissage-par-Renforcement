PPO ET APPLICATION STREAMLIT
Installation : pip install -r requirements.txt   (Python 3.11)
Toutes les commandes se lancent depuis ce dossier.

Entraînement et évaluation
  python scripts\train_seeds.py      PPO - 60 variables (5 seeds, environ 1 h)
  python scripts\train_combo.py      PPO - Volatilité (5 seeds, environ 1 h)
  python scripts\recap.py            validation 1990-1999
  python scripts\test_final.py       test 2000-2026
  python src\benchmarks.py           variance minimale et HRP
  python scripts\figures.py          figures dans figures\
Analyses : check_alignment.py, correlation.py, ablation_val.py, compare_pca_quick.py,
  eval_test.py, eval_test_pca.py, make_winsor_data.py puis train_winsor.py, synthetic.py

Application : python -m streamlit run dashboard.py
Paper trading simulé (aucun ordre réel) : python paper_trading.py   (résultats dans paper\)

Contenu : data\ (données), src\ (environnement, métriques, références), scripts\, models\ (PPO, plus des copies des
modèles A2C et SAC utilisés par l'application), core\ et ui\ (application), results\, figures\.
Résumés détaillés : RESUME_PPO.txt et RESUME_STREAMLIT.txt.
