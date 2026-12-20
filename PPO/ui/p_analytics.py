import pandas as pd, streamlit as st
from core.config import AGENTS
from core.service import run_agent, get_portfolio_metrics, get_benchmarks
from core.metrics import performance_summary
from ui import theme, charts
from ui.common_ui import agent_picker, period_picker

theme.setup()
st.title("Analyse de performance")
theme.banner(theme.HIST_BANNER)

c1, c2, c3 = st.columns([2, 1, 2])
with c1:
    key = agent_picker(key="an_agent")
spec = AGENTS[key]
seed = c2.selectbox("Seed (courbes)", spec.seeds, key="an_seed")
with c3:
    period = period_picker(key="an_period")

with st.spinner("Calcul des 5 trajectoires (mise en cache ensuite)…"):
    res = run_agent(key, seed, period)
    table = get_portfolio_metrics(key, period)
bench = get_benchmarks(period, spec.cost)

s = performance_summary(res.returns, res.turnover)
m = st.columns(6)
m[0].metric("Rendement annualisé", f"{s['Rdt_ann']:.1%}")
m[1].metric("CAGR", f"{s['CAGR']:.1%}")
m[2].metric("Sharpe", f"{s['Sharpe']:.2f}")
m[3].metric("Sortino", f"{s['Sortino']:.2f}")
m[4].metric("Max drawdown", f"{s['MaxDD']:.1%}")
m[5].metric("Turnover / an", f"{s['Turnover_an']:.2f}")
st.caption(f"Seed {seed}. Sharpe sans taux sans risque. Sortino = définition du projet (écart-type des rendements négatifs).")

cap = st.number_input("Capital fictif initial", 1000, 10_000_000, 100_000, step=10_000)
curves = {f"{spec.short} (seed {seed})": res.nav * cap}
for name, (r, _) in bench.items():
    curves[name] = (1 + r).cumprod() * cap
log = st.toggle("Échelle logarithmique", value=False)
st.plotly_chart(charts.growth(curves, "Valeur du portefeuille (fictive)", log=log), width="stretch")

cum = {k: v / cap - 1 for k, v in curves.items()}
st.plotly_chart(charts.growth(cum, "Rendement cumulé").update_yaxes(tickformat=".0%"), width="stretch")
st.plotly_chart(charts.drawdown({f"{spec.short} (seed {seed})": res.returns, **{n: r for n, (r, _) in bench.items()}}), width="stretch")
st.plotly_chart(charts.rolling_turnover(res.turnover), width="stretch")

which = st.radio("Poids affichés", ["Exécutés", "Cibles de l'agent"], horizontal=True)
st.plotly_chart(charts.weights_area(res.w_exec if which == "Exécutés" else res.w_target), width="stretch")

st.subheader("Métriques par seed et moyenne")
cols = ["Rdt_ann", "CAGR", "Vol", "Sharpe", "Sortino", "MaxDD", "Turnover_an"]
st.dataframe(table[cols].style.format({"Rdt_ann": "{:.1%}", "CAGR": "{:.1%}", "Vol": "{:.1%}", "Sharpe": "{:.2f}",
                                       "Sortino": "{:.2f}", "MaxDD": "{:.1%}", "Turnover_an": "{:.2f}"}), width="stretch")
