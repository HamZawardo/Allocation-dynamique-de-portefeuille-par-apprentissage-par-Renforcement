import time
import pandas as pd, streamlit as st
from core.config import AGENTS
from core.data import get_period
from core.service import new_simulation, benchmarks_between
from core.engine import classify_trade
from ui import theme, charts
from ui.common_ui import agent_picker, period_picker

theme.setup()
st.title("Simulation interactive")
theme.banner(theme.HIST_BANNER)

# ---------------------------------------------------------------- contrôles
c1, c2, c3 = st.columns([2, 1, 2])
with c1:
    key = agent_picker(key="sim_agent")
spec = AGENTS[key]
with c2:
    seed = st.selectbox("Seed", spec.seeds, key="sim_seed")
with c3:
    period = period_picker(key="sim_period")
F, R = get_period(spec, period)
d0, d1 = R.index.min().date(), R.index.max().date()
c4, c5, c6, c7 = st.columns(4)
start = c4.date_input("Début", d0, min_value=d0, max_value=d1, key="sim_start")
end = c5.date_input("Fin", d1, min_value=d0, max_value=d1, key="sim_end")
per_tick = c6.select_slider("Jours par étape", [1, 5, 10, 21, 63], value=21, key="sim_speed")
capital = c7.number_input("Capital fictif initial", 1000, 10_000_000, 100_000, step=10_000, key="sim_cap")
if start >= end:
    st.error("La date de début doit précéder la date de fin.")
    st.stop()
if (pd.Timestamp(start) != pd.Timestamp(d0)):
    st.info("Simulation lancée à une date intermédiaire : elle repart de 1/N à cette date "
            "(l'état du portefeuille n'est pas celui de la trajectoire complète depuis le début de la période).")

# ----------------------------------------------------------------- état
sig = ("v2", key, seed, period, str(start), str(end))
ss = st.session_state
if ss.get("sim_sig") != sig:
    with st.spinner("Chargement du modèle…"):
        ss.sim = new_simulation(key, seed, period, start=str(start), end=str(end))
    ss.sim_sig, ss.running = sig, False
    with st.spinner("Calcul des références (variance minimale, HRP)…"):
        ss.bench = {n: r for n, (r, _) in benchmarks_between(
            str(ss.sim.R.index[0]), str(ss.sim.R.index[-1])).items()}
sim = ss.sim

b1, b2, b3, b4 = st.columns(4)
if b1.button("▶ Démarrer / reprendre", width="stretch", disabled=sim.done):
    ss.running = True
if b2.button("⏸ Pause", width="stretch"):
    ss.running = False
if b3.button("⏭ +1 jour", width="stretch", disabled=sim.done):
    ss.running = False
    sim.step()
if b4.button("↺ Redémarrer", width="stretch"):
    sim.reset(); ss.running = False

if ss.running:
    for _ in range(per_tick):
        if sim.done:
            break
        sim.step()
    if sim.done:
        ss.running = False

# --------------------------------------------------------------- affichage
if sim.t == 0:
    st.info("Appuie sur **Démarrer** : l'agent décidera jour après jour, avec les seules informations disponibles à chaque date.")
    st.stop()

res = sim.result()
last = res.returns.index[-1]
nav = res.nav * capital
m = st.columns(5)
m[0].metric("Date simulée", str(last.date()))
m[1].metric("Capital", f"{nav.iloc[-1]:,.0f}", f"{res.nav.iloc[-1]-1:+.1%} depuis le début")
m[2].metric("Rendement du jour", f"{res.returns.iloc[-1]:+.2%}")
m[3].metric("Turnover du jour", f"{res.turnover.iloc[-1]:.2%}")
m[4].metric("Coût du jour", f"{res.cost_paid.iloc[-1]*res.nav.shift(1).fillna(1).iloc[-1]*capital:,.2f}")
st.progress(sim.t / sim.n_steps, text=f"{sim.t} / {sim.n_steps} jours simulés" + (" · terminé" if sim.done else ""))

nav_start = float(res.nav.shift(1).fillna(1.0).iloc[-1])
before, tgt, exe, aft = (x.iloc[-1] for x in (res.w_before, res.w_target, res.w_exec, res.w_after))
delta = exe - before
tbl = pd.DataFrame({
    "Avant (après dérive)": before, "Cible agent": tgt, "Exécuté": exe,
    "Δ poids (pts)": delta * 100,
    "Action": [classify_trade(d) for d in delta],
    "Montant échangé": delta * nav_start * capital,
    "Fin de journée (après marché)": aft,
})
left, right = st.columns([3, 2])
with left:
    st.plotly_chart(charts.weights_bars(before, tgt, exe), width="stretch")
with right:
    st.dataframe(tbl.style.format({"Avant (après dérive)": "{:.1%}", "Cible agent": "{:.1%}", "Exécuté": "{:.1%}",
                                   "Δ poids (pts)": "{:+.2f}", "Montant échangé": "{:+,.0f}",
                                   "Fin de journée (après marché)": "{:.1%}"}), width="stretch", height=400)
st.caption(f"Le lissage ({spec.smooth:g}) fait que l'agent ne se déplace que de {1 - spec.smooth:.0%} de l'écart vers sa cible chaque jour. "
           "Le montant échangé = Δ poids × valeur du portefeuille au début du jour ; les frais sont prélevés ensuite. "
           "Rendement et poids de fin de journée utilisent le rendement de marché du jour simulé.")

n = len(res.nav)
courbes = {f"{spec.short} (seed {seed})": nav}
for nom, serie in ss.bench.items():
    courbes[nom] = (1 + serie.iloc[:n]).cumprod() * capital
st.subheader("Capital fictif : agent et références")
cols = st.columns(len(courbes))
for c, (nom, v) in zip(cols, courbes.items()):
    c.metric(nom, f"{v.iloc[-1]:,.0f}", f"{v.iloc[-1] / capital - 1:+.1%}")
st.plotly_chart(charts.growth(courbes, title="Évolution du capital (fictif)"), width="stretch")
st.plotly_chart(charts.weights_area(res.w_exec, "Allocation exécutée jusqu'à la date simulée"), width="stretch")

if ss.running:
    time.sleep(0.15)
    st.rerun()
