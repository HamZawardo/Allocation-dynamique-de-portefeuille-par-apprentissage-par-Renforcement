import pandas as pd, streamlit as st
from core.config import RESULTS_DIR
from ui import theme

theme.setup()
st.title("Méthodologie")
theme.banner(theme.HIST_BANNER)

st.header("Les trois algorithmes")
st.markdown("""
- **PPO** (Proximal Policy Optimization) : méthode acteur-critique *on-policy* qui limite l'ampleur de chaque mise à jour de la politique
  (rognage du ratio de probabilités à ±0,2), pour un apprentissage stable.
- **A2C** (Advantage Actor-Critic) : acteur-critique synchrone qui met à jour la politique avec l'*avantage* estimé (écart entre rendement obtenu et valeur attendue). *Intégré : un checkpoint (seed 0), hyperparamètres Optuna, 500 000 pas.*
- **SAC** (Soft Actor-Critic) : méthode *off-policy* à entropie maximale, avec rejeu d'expériences ; l'action est bornée par une transformation tanh. *Intégré : un checkpoint (seed 42), 100 000 pas.*

Intégrés : PPO (deux configurations, 5 seeds chacune), A2C (une seed) et SAC (deux configurations). **Les agents n'ont pas exactement la même configuration** :
PPO utilise des features normalisées (scaler ajusté sur le train) et un lissage de 0,9 ; l'A2C intégré utilise des features **brutes**,
un lissage de 0,5, λ = 0,001 et une récompense multipliée par 100. Le SAC utilise une action dans [−1, 1], des poids softmax(5 × action) plafonnés à 30 % par secteur, aucun lissage et des features normalisées puis écrêtées à ±5. Frais de transaction (0,1 %) et périodes sont identiques.
""")

st.header("Environnement et récompense")
st.markdown(r"""
- **Observation** : features normalisées du jour *t* + poids actuels du portefeuille (après dérive).
  PPO – 60 variables : 60 features (rendement passé, momentum 5/20/60 j, volatilité 20/60 j, par secteur) → 70 entrées.
  PPO – Volatilité : 20 features de volatilité → 30 entrées.
- **Action** : 10 scores dans [−5, 5] → *softmax* → poids cibles positifs de somme 1 (pas de vente à découvert, pas de levier).
- **Lissage** : poids exécutés = 0,9 × poids actuels + 0,1 × cibles.
- **Frais** : 0,1 % × turnover (somme des |variations de poids|).
- **Récompense** : $\log(1+r_{net}) - \kappa\,\text{turnover} - \lambda\,r_{net}^2$, avec κ = 0,002 et λ = 2 (PPO – 60 variables) ou 10 (PPO – Volatilité).
- **Alignement** : les features sont décalées d'un jour ; l'agent décide avec l'information jusqu'à la veille et reçoit le rendement du jour.
""")

st.header("Entraînement, validation, test")
st.markdown("""
| Jeu | Période | Usage |
|---|---|---|
| Entraînement | 1926–1989 | apprentissage (épisodes de 252 jours, départ aléatoire) |
| Validation | 1990–1999 | choix des configurations |
| Test | 2000–2026 | évaluation hors échantillon |

Normalisation des features ajustée **sur le train seul**. PPO : 200 000 pas, 5 seeds, lr 3e-4, MLP 64×64 (tanh).
L'application n'entraîne rien : elle charge les checkpoints et fait de l'inférence déterministe.
""")

st.header("Métriques")
st.markdown("""
Sharpe et Sortino annualisés (×√252), sans taux sans risque. **Le Sortino du projet** utilise l'écart-type des seuls rendements
négatifs, ce qui diffère de la déviation downside classique. Turnover annuel = moyenne journalière × 252.
Backtest depuis 1/N en début de période. Références (mêmes frais) : équipondéré rééquilibré chaque jour, buy-and-hold, variance minimale (long-only, covariance de Ledoit-Wolf) et HRP, fenêtre de 252 jours, rééquilibrage tous les 21 jours.
""")

st.header("Résultats de référence du projet")
f = RESULTS_DIR / "recap_validation.csv"
if f.exists():
    st.caption("Validation 1990–1999")
    st.dataframe(pd.read_csv(f, index_col=0), width="stretch")
st.markdown("""
Test 2000–2026 (Sharpe) : PPO – 60 variables ≈ 0,54 · PPO – Volatilité ≈ 0,57 · équipondéré 0,57 · buy-and-hold 0,57 · variance minimale 0,58 · HRP 0,62.
**PPO ne surpasse pas les références simples** sur ces périodes.
""")

st.header("Limites et risques")
st.warning("""
- Un backtest est un rejeu du passé : il ne garantit rien sur l'avenir.
- Le jeu de test a été consulté plusieurs fois ; les essais ajoutés après la première évaluation sont exploratoires.
- Frais et lissage simplifiés : pas d'impact de marché, de fiscalité, de liquidité ni de contraintes d'exécution.
- Portefeuilles sectoriels (indices) : non directement investissables, sans coût de réplication.
- Résultats sensibles à la seed et à la période ; peu de différence significative entre PPO et les références.
- Application pédagogique : aucune recommandation d'investissement.
""")
