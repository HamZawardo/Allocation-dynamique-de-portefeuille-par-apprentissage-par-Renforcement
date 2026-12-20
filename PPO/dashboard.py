"""Point d'entrée : streamlit run dashboard.py
(st.navigation : le dossier pages/ de l'ancienne application est ignoré.)"""
import streamlit as st

st.set_page_config(page_title="RL Portfolio Allocation · EMI", page_icon="📈", layout="wide")
nav = st.navigation([
    st.Page("ui/p_overview.py", title="Vue d'ensemble", icon="🏠", default=True),
    st.Page("ui/p_simulation.py", title="Simulation interactive", icon="🎬"),
    st.Page("ui/p_analytics.py", title="Analyse de performance", icon="📊"),
    st.Page("ui/p_compare.py", title="Comparaison des agents", icon="⚖️"),
    st.Page("ui/p_method.py", title="Méthodologie", icon="📚"),
])
nav.run()
