import pandas as pd, streamlit as st
from core.config import AGENTS
from core.service import run_agent, get_portfolio_metrics, get_benchmarks
from core.metrics import performance_summary
from ui import theme, charts
from ui.common_ui import available_agents, period_picker

theme.setup()
st.title("Comparaison des agents")
theme.banner(theme.HIST_BANNER)
av = available_agents()
c1, c2 = st.columns([3, 2])
with c1:
    picked = st.multiselect("Agents", list(av), default=list(av), format_func=lambda k: AGENTS[k].label)
with c2:
    period = period_picker(key="cmp_period")
seed = st.selectbox("Seed utilisée pour les courbes (si disponible)", (0, 1, 2, 3, 4))
missing = [a for a in ("A2C", "SAC") if not any(sp.algo == a for sp in av.values())]
st.info("Même période et mêmes frais de transaction (0,1 %) pour tous. "
        + (f"Pas encore intégré : {', '.join(missing)}. " if missing else "")
        + "Chaque agent garde sa propre configuration (lissage, pénalités, features) : voir le tableau ci-dessous.")
with st.expander("Configuration de chaque agent"):
    if picked:
        cfg_tbl = {k: {"Algorithme": AGENTS[k].algo,
                       "Features": "normalisées" if AGENTS[k].scale_features else "brutes",
                       "Lissage": AGENTS[k].smooth, "Température softmax": AGENTS[k].temp,
                       "Plafond de poids": AGENTS[k].max_w or "aucun", "λ (risque)": AGENTS[k].lam, "Frais": AGENTS[k].cost,
                       "Seeds disponibles": len(AGENTS[k].seeds), "Remarque": AGENTS[k].note} for k in picked}
        st.dataframe(pd.DataFrame(cfg_tbl).T.rename(index={k: AGENTS[k].short for k in AGENTS}).astype(str), width="stretch")
if not picked:
    st.stop()

with st.spinner("Calcul (mise en cache ensuite)…"):
    rows, curves, rets = {}, {}, {}
    for k in picked:
        tab = get_portfolio_metrics(k, period)
        rows[k] = tab.loc["Moyenne"]
        rows[k]["Sharpe_std"] = tab.drop("Moyenne")["Sharpe"].std()
        r = run_agent(k, seed if seed in AGENTS[k].seeds else AGENTS[k].seeds[0], period)
        curves[k], rets[k] = r.nav, r.returns
    bench = get_benchmarks(period)
for n, (r, t) in bench.items():
    d = pd.Series(performance_summary(r, t)); d["Sharpe_std"] = float("nan")
    rows[n] = d
    curves[n] = (1 + r).cumprod(); rets[n] = r
df = pd.DataFrame(rows).T
_nom = {k: AGENTS[k].short for k in AGENTS}
df = df.rename(index=_nom)
curves = {_nom.get(k, k): v for k, v in curves.items()}
rets = {_nom.get(k, k): v for k, v in rets.items()}

st.subheader("Métriques (agents : moyenne sur les seeds)")
show = df[["Rdt_ann", "CAGR", "Sharpe", "Sharpe_std", "Sortino", "MaxDD", "Turnover_an"]].rename(columns={"Sharpe_std": "Sharpe ± (seeds)"})
st.dataframe(show.style.format({"Rdt_ann": "{:.1%}", "CAGR": "{:.1%}", "Sharpe": "{:.2f}", "Sharpe ± (seeds)": "{:.2f}",
                                "Sortino": "{:.2f}", "MaxDD": "{:.1%}", "Turnover_an": "{:.2f}"}, na_rep="—"), width="stretch")
st.plotly_chart(charts.growth(curves, f"Croissance de 1 (agents : seed {seed})", log=st.toggle("Échelle log", False)), width="stretch")
g = st.columns(2)
g[0].plotly_chart(charts.metric_bars(df, "Sharpe", "Sharpe"), width="stretch")
g[1].plotly_chart(charts.metric_bars(df, "Sortino", "Sortino"), width="stretch")
g = st.columns(3)
g[0].plotly_chart(charts.metric_bars(df, "Rdt_ann", "Rendement annualisé", pct=True), width="stretch")
g[1].plotly_chart(charts.metric_bars(df, "MaxDD", "Max drawdown", pct=True), width="stretch")
g[2].plotly_chart(charts.metric_bars(df, "Turnover_an", "Turnover / an"), width="stretch")
st.plotly_chart(charts.drawdown(rets), width="stretch")
if period == "test":
    st.caption("Le jeu de test a été consulté plusieurs fois pendant le projet : ces résultats ne sont pas un test totalement vierge.")
