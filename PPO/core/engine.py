"""Moteur de simulation pas à pas (historique), fidèle à PortfolioEnv.step de src/common.py.

Au jour t (ligne t des données) :
  1. observation = [features normalisées X[t], poids actuels après dérive]
     (les features sont décalées d'un jour dans les données : X[t] n'utilise que
      l'information jusqu'à la clôture de t-1) ;
  2. l'agent produit des scores -> softmax -> POIDS CIBLES ;
  3. POIDS EXÉCUTÉS = smooth*poids_avant + (1-smooth)*cibles ; turnover = somme |exécutés - avant| ;
  4. rendement brut du jour t = exécutés . R[t] ; net = (1 - cost*turnover)*(1 + brut) - 1 ;
  5. POIDS APRÈS MARCHÉ = exécutés*(1+R[t])/(1+brut) (dérive) -> poids 'avant' du jour suivant.
Aucun rendement futur n'entre dans l'observation. Comme l'environnement d'origine de PPO,
la simulation fait len(données)-1 pas ; pour les agents 'full_period' (A2C, SAC) elle fait len(données) pas.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np, pandas as pd
from .agents import RLAgent, softmax


@dataclass
class SimulationResult:
    returns: pd.Series          # rendements nets journaliers
    turnover: pd.Series
    nav: pd.Series              # valeur du portefeuille en fin de journée (base 1)
    gross_returns: pd.Series
    cost_paid: pd.Series        # coût de transaction, en fraction de la valeur du portefeuille
    w_target: pd.DataFrame      # poids cibles de l'agent
    w_before: pd.DataFrame      # poids avant rééquilibrage (après dérive de la veille)
    w_exec: pd.DataFrame        # poids réellement détenus pendant la journée (après lissage)
    w_after: pd.DataFrame       # poids en fin de journée (après mouvement de marché)

    @property
    def trades(self) -> pd.DataFrame:
        """Variation de poids due au rééquilibrage (exécutés - avant), en fraction du portefeuille."""
        return self.w_exec - self.w_before


class Simulation:
    def __init__(self, agent: RLAgent, F: pd.DataFrame, R: pd.DataFrame):
        assert F.index.equals(R.index), "features et rendements doivent partager le même index"
        self.agent, self.F, self.R = agent, F, R
        self.X = F.values.astype(np.float32)
        self.Rv = R.values.astype(np.float32)
        self.n = self.Rv.shape[1]
        exp = self.X.shape[1] + self.n
        if agent.obs_dim != exp:
            raise ValueError(f"Observation incompatible : modèle={agent.obs_dim}, données={exp}")
        self.cost, self.smooth = agent.spec.cost, agent.spec.smooth
        self.n_steps = len(self.X) if agent.spec.full_period else len(self.X) - 1
        self.reset()

    # ---- état -------------------------------------------------------
    def reset(self):
        self.t = 0
        self.w = np.ones(self.n) / self.n
        self.nav = 1.0
        self._rows, self._W = [], {k: [] for k in ("tgt", "bef", "exe", "aft")}

    @property
    def done(self) -> bool:
        return self.t >= self.n_steps

    @property
    def date(self) -> pd.Timestamp:
        return self.R.index[min(self.t, len(self.R) - 1)]

    # ---- un pas -----------------------------------------------------
    def step(self) -> dict:
        if self.done:
            raise StopIteration("Simulation terminée")
        t = self.t
        w_bef = self.w.copy()
        obs = np.concatenate([self.X[t], w_bef]).astype(np.float32)
        w_tgt = self.agent.action_to_weights(self.agent.predict_action(obs))
        w_exe = self.smooth * w_bef + (1 - self.smooth) * w_tgt
        turnover = float(np.abs(w_exe - w_bef).sum())
        r = self.Rv[t]
        gross = float(w_exe @ r)
        factor = (1 - self.cost * turnover) * (1 + gross)
        w_aft = w_exe * (1 + r) / (1 + gross)
        nav0, self.nav = self.nav, self.nav * factor
        self.w, self.t = w_aft, t + 1
        row = dict(date=self.R.index[t], nav_start=nav0, nav_end=self.nav, net_ret=factor - 1,
                   gross_ret=gross, turnover=turnover, cost_paid=self.cost * turnover * (1 + gross))
        self._rows.append(row)
        for k, v in zip(("tgt", "bef", "exe", "aft"), (w_tgt, w_bef, w_exe, w_aft)):
            self._W[k].append(np.asarray(v, dtype=np.float64))
        return {**row, "w_target": w_tgt, "w_before": w_bef, "w_exec": w_exe, "w_after": w_aft}

    # ---- exécution complète / résultats ----------------------------
    def run_all(self) -> SimulationResult:
        while not self.done:
            self.step()
        return self.result()

    def result(self) -> SimulationResult:
        df = pd.DataFrame(self._rows).set_index("date")
        cols = list(self.R.columns)
        W = {k: pd.DataFrame(np.vstack(v), index=df.index, columns=cols) for k, v in self._W.items()}
        return SimulationResult(
            returns=df["net_ret"], turnover=df["turnover"], nav=df["nav_end"],
            gross_returns=df["gross_ret"], cost_paid=df["cost_paid"],
            w_target=W["tgt"], w_before=W["bef"], w_exec=W["exe"], w_after=W["aft"])


def classify_trade(delta: float, threshold: float = 0.0005) -> str:
    """Étiquette d'affichage d'une variation de poids (|Δ| < 0,05 pt de portefeuille = maintien)."""
    return "Achat" if delta > threshold else "Vente" if delta < -threshold else "Maintien"
