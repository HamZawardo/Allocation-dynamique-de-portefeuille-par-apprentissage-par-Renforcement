import streamlit as st

COLORS = {"PPO – 60 variables": "#4F8BF9", "PPO – Volatilité": "#00D4AA", "A2C – Optuna": "#F5A623",
          "SAC – Sans lissage": "#C77DFF", "SAC – Volatilité": "#E879F9",
          "Équipondéré": "#9AA5B1", "Buy-and-hold": "#6B7785", "Variance minimale": "#FF6B6B", "HRP": "#FACC15"}
SECTOR_COLORS = ["#4F8BF9", "#00D4AA", "#F5A623", "#C77DFF", "#FF6B6B",
                 "#2DD4BF", "#FACC15", "#FB7185", "#60A5FA", "#A3E635"]

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
div[data-testid="stMetric"] {background:#161B22; border:1px solid #232B36; border-radius:10px; padding:10px 14px;}
.banner {border-left:4px solid #F5A623; background:#1c2128; padding:10px 14px; border-radius:6px; margin-bottom:14px; font-size:0.92rem;}
.banner.ok {border-left-color:#00D4AA;} .banner.warn {border-left-color:#FF6B6B;}
</style>
"""


def setup():
    st.markdown(CSS, unsafe_allow_html=True)


def banner(text: str, kind: str = ""):
    st.markdown(f'<div class="banner {kind}">{text}</div>', unsafe_allow_html=True)


HIST_BANNER = ("<b>SIMULATION HISTORIQUE</b> — rejeu de données passées avec des agents entraînés. "
               "Ce ne sont ni des données de marché en temps réel ni du trading réel.")


def pct(x, d=1):
    return f"{x*100:.{d}f} %"
