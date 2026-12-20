import pandas as pd, plotly.graph_objects as go, streamlit as st
from core.config import AGENTS, SECTORS, PERIODS
from core.data import get_returns
from ui import theme
from ui.common_ui import available_agents

theme.setup()
st.title("Allocation dynamique de portefeuille par apprentissage par renforcement")
st.caption("École Mohammadia d'Ingénieurs (EMI) · filière MIS · projet académique")
theme.banner(theme.HIST_BANNER)

st.markdown("""
Un agent d'**apprentissage par renforcement** observe chaque jour des indicateurs de marché
(rendements passés, momentum, volatilité) ainsi que l'état de son portefeuille, puis choisit la répartition
du capital entre **10 portefeuilles sectoriels Fama-French**. Il est récompensé par le rendement logarithmique net
de frais, pénalisé pour le turnover et pour le risque. Trois algorithmes sont étudiés :
**PPO**, **A2C** et **SAC**.
""")

av = available_agents()
c = st.columns(3)
for col, a in zip(c, ("PPO", "A2C", "SAC")):
    col.metric(a, "intégré" if any(s.algo == a for s in av.values()) else "à intégrer")

st.subheader("Les 10 secteurs")
names = {"NoDur": "Biens de consommation non durables", "Durbl": "Biens durables", "Manuf": "Industrie manufacturière",
         "Enrgy": "Énergie (pétrole, gaz, charbon)", "HiTec": "Haute technologie", "Telcm": "Télécommunications",
         "Shops": "Commerce de gros et de détail", "Hlth": "Santé", "Utils": "Services publics", "Other": "Autres (mines, construction, transport, finance…)"}
st.dataframe(pd.DataFrame({"Code": SECTORS, "Secteur": [names[s] for s in SECTORS]}), hide_index=True, width="stretch")

st.subheader("Découpage chronologique des données")
rows = []
for k in ("train", "val", "test"):
    R = get_returns(k)
    rows.append({"Période": PERIODS[k], "Début": R.index.min().date(), "Fin": R.index.max().date(), "Jours": len(R)})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.caption("Les données s'arrêtent à la date ci-dessus : elles sont historiques, pas du temps réel.")

st.subheader("Architecture")
st.code("""données (features.csv, returns.csv)
   └─ StandardScaler ajusté sur 1926-1989 seulement
        └─ observation(t) = [features(t), poids actuels]
             └─ agent PPO / A2C / SAC (checkpoint figé, inférence déterministe)
                  └─ scores → softmax → poids cibles
                       └─ lissage (0,9·poids + 0,1·cible) → poids exécutés, frais 0,1 % du turnover
                            └─ rendement du jour t → dérive des poids → jour suivant""", language="text")
st.markdown("**Pages** : simulation interactive · analyses de performance · comparaison des agents · méthodologie.")
