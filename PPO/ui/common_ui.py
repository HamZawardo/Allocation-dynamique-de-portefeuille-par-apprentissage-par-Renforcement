import streamlit as st
from core.config import AGENTS, MODELS_DIR, PERIODS


def available_agents() -> dict:
    return {k: s for k, s in AGENTS.items()
            if all((MODELS_DIR / f"{s.prefix}_seed{x}.zip").exists() for x in s.seeds)}


def agent_picker(label="Agent", key=None):
    av = available_agents()
    if not av:
        st.error("Aucun checkpoint trouvé dans models/.")
        st.stop()
    return st.selectbox(label, list(av), format_func=lambda k: AGENTS[k].label, key=key)


def period_picker(key=None, default="test", allow_train=True):
    opts = ["val", "test"] + (["train"] if allow_train else [])
    p = st.selectbox("Période", opts, index=opts.index(default), key=key, format_func=lambda k: PERIODS[k])
    if p == "train":
        st.warning("Période d'entraînement : les agents l'ont vue pendant l'apprentissage. "
                   "Les performances y sont **in-sample** et ne mesurent pas la capacité de généralisation.")
    return p
