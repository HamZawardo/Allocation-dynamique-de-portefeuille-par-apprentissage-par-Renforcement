"""Paper trading quotidien de PPO (essai 2). Simulation uniquement, aucun ordre réel.

python paper_trading.py     # à lancer après la clôture de New York

Le modèle est figé : chaque lancement rejoue la simulation depuis DEBUT,
donc un jour oublié ne pose pas de problème.
"""
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import yfinance as yf
from stable_baselines3 import PPO
from common import DATA, MODELS

DEBUT = "2026-12-17"          # première clôture de la simulation
COUT, LISSAGE = 0.001, 0.9
# ETF proches des secteurs Fama-French (approximation, pas une équivalence)
ETF = {"NoDur": "XLP", "Durbl": "XLY", "Manuf": "XLI", "Enrgy": "XLE", "HiTec": "XLK",
       "Telcm": "IYZ", "Shops": "XRT", "Hlth": "XLV", "Utils": "XLU", "Other": "XLF"}

f = pd.read_csv(DATA / "features.csv", parse_dates=["Dates"], index_col="Dates")
r = pd.read_csv(DATA / "returns.csv", parse_dates=["Dates"], index_col="Dates")
secteurs = list(r.columns)
colonnes = [c for c in f.columns if c.startswith("volatility")]


def volatilites(rend):
    """Volatilités calculées jusqu'au jour inclus, dans l'ordre de l'entraînement."""
    out = {}
    for c in colonnes:
        _, n, s = c.split("_", 2)
        out[c] = rend[s].rolling(int(n)).std() * np.sqrt(252)   # annualisée
    return pd.DataFrame(out)


# Garde-fou : la formule doit reproduire exactement features.csv
ref = volatilites(r).shift(1).iloc[100:]
if not np.allclose(ref.values, f[colonnes].iloc[100:].values, rtol=1e-3, atol=1e-6):
    ratio = np.nanmedian(f[colonnes].iloc[100:].values / ref.values)
    sys.exit(f"ARRÊT : formule différente de features.csv (rapport médian {ratio:.4f}).")

train = f.loc[:"1989", colonnes]
moy, ecart = train.mean(), train.std(ddof=0)      # comme StandardScaler

# Prix récents (6 mois avant DEBUT pour remplir les fenêtres)
debut_dl = pd.Timestamp(DEBUT) - pd.Timedelta(days=200)
prix = yf.download(list(ETF.values()), start=debut_dl, auto_adjust=True, progress=False)["Close"]
prix = prix[[ETF[s] for s in secteurs]].dropna()
prix.columns = secteurs
ny = datetime.now(ZoneInfo("America/New_York"))
if (ny.hour, ny.minute) < (16, 30):                # séance du jour pas terminée
    prix = prix[prix.index.date < ny.date()]
if prix.empty or (pd.Timestamp(ny.date()) - prix.index[-1]).days > 6:
    sys.exit("ARRÊT : données absentes ou trop anciennes.")

rend = prix.pct_change().dropna()
X = ((volatilites(rend) - moy) / ecart).dropna()
jours = X.index[X.index >= DEBUT]
if len(jours) == 0:
    sys.exit("Pas encore de clôture à partir de DEBUT.")

modeles = [PPO.load(MODELS / f"ppo_vol_lam10_seed{s}") for s in range(5)]
N = len(secteurs)
cible_ew = np.ones(N) / N
w, w_ew = cible_ew.copy(), cible_ew.copy()
valeur, valeur_ew = 1.0, 1.0
journal = [{"date": jours[0], "PPO": 1.0, "Equal-weight": 1.0}]

for i, jour in enumerate(jours):
    obs = np.concatenate([X.loc[jour].values, w]).astype(np.float32)
    cibles = []
    for m in modeles:
        a = m.predict(obs, deterministic=True)[0]
        e = np.exp(a - a.max())
        cibles.append(e / e.sum())
    nouveau = LISSAGE * w + (1 - LISSAGE) * np.mean(cibles, axis=0)

    if i == len(jours) - 1:                        # décision du jour, résultat inconnu
        break

    suivant = jours[i + 1]
    ret = rend.loc[suivant, secteurs].values
    gain = nouveau @ ret
    valeur *= (1 - COUT * np.abs(nouveau - w).sum()) * (1 + gain)
    w = nouveau * (1 + ret) / (1 + gain)
    gain_ew = cible_ew @ ret
    valeur_ew *= (1 - COUT * np.abs(cible_ew - w_ew).sum()) * (1 + gain_ew)
    w_ew = cible_ew * (1 + ret) / (1 + gain_ew)
    journal.append({"date": suivant, "PPO": valeur, "Equal-weight": valeur_ew})

sortie = ROOT / "paper"
sortie.mkdir(exist_ok=True)
pd.DataFrame(journal).to_csv(sortie / "journal.csv", index=False)
ordres = pd.DataFrame({"secteur": secteurs, "ETF": [ETF[s] for s in secteurs],
                       "poids_actuel": w, "poids_cible": nouveau, "ordre": nouveau - w})
ordres["cloture"] = jours[-1].date()
ordres.to_csv(sortie / "ordres.csv", index=False)

# Historique des décisions telles qu'elles ont été prises (jamais réécrit)
hist = sortie / "decisions.csv"
deja = hist.exists() and str(jours[-1].date()) in hist.read_text()
if not deja:
    ordres.assign(enregistre_le=datetime.now().isoformat(timespec="seconds")).to_csv(
        hist, mode="a", header=not hist.exists(), index=False)

print(f"Décision après la clôture du {jours[-1].date()}")
print(ordres.drop(columns="cloture").round(4).to_string(index=False))
print(f"\nValeur PPO {valeur:.4f} | Equal-weight {valeur_ew:.4f}")