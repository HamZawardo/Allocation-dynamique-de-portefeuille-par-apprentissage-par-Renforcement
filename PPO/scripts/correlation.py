import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from common import DATA, RESULTS, ROOT

FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)

f = pd.read_csv(DATA / "features.csv", parse_dates=["Dates"], index_col="Dates")
r = pd.read_csv(DATA / "returns.csv",  parse_dates=["Dates"], index_col="Dates")
f, r = f.loc[:"1989"], r.loc[:"1989"]                      # TRAIN seulement
secteurs = list(r.columns)
types = list(dict.fromkeys(c.rsplit("_", 1)[0] for c in f.columns))
print("Types de features :", types, "| lignes :", len(f))

def heatmap(ax, M, titre):
    im = ax.imshow(M.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(M.columns))); ax.set_xticklabels(M.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(M.index)));   ax.set_yticklabels(M.index)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title(titre); plt.colorbar(im, ax=ax, fraction=0.046)

# 1) Corrélation entre types de features, moyennée sur les secteurs
C = sum(f[[f"{t}_{s}" for t in types]].corr().values for s in secteurs) / len(secteurs)
C = pd.DataFrame(C, index=types, columns=types)
print("\n=== Corrélation entre types de features (moyenne des 10 secteurs) ===")
print(C.round(2))

# 2) Paires fortement corrélées parmi les 60 colonnes
M = f.corr()
iu = np.triu_indices_from(M, 1)
paires = pd.DataFrame({"a": M.index[iu[0]], "b": M.columns[iu[1]], "corr": M.values[iu]})
fortes = paires[paires["corr"].abs() > 0.9].sort_values("corr", key=abs, ascending=False)
print(f"\n{len(fortes)} paires avec |corr| > 0,9 sur {len(paires)}")
print(fortes.head(10).to_string(index=False))
fortes.to_csv(RESULTS / "paires_correlees.csv", index=False)

# 3) PCA : combien de dimensions indépendantes ?
ev = PCA().fit(StandardScaler().fit_transform(f)).explained_variance_ratio_.cumsum()
print("\nComposantes PCA pour 80 % / 90 % / 95 % de variance :",
      [int(np.argmax(ev >= p)) + 1 for p in (0.80, 0.90, 0.95)], "sur", f.shape[1])

# 4) Pouvoir prédictif : feature[t] contre rendement[t], puis contre |rendement[t]|
ic_r = pd.DataFrame({t: [f[f"{t}_{s}"].corr(r[s], method="spearman") for s in secteurs]
                     for t in types}, index=secteurs)
ic_a = pd.DataFrame({t: [f[f"{t}_{s}"].corr(r[s].abs(), method="spearman") for s in secteurs]
                     for t in types}, index=secteurs)
resume = pd.DataFrame({"corr moy. avec rendement": ic_r.mean(),
                       "corr moy. avec |rendement|": ic_a.mean()})
print("\n=== Pouvoir prédictif (Spearman, moyenne sur les 10 secteurs) ===")
print(resume.round(3))
print(f"Erreur-type d'une corrélation sur {len(f)} jours : environ {1/np.sqrt(len(f)):.3f}")
resume.to_csv(RESULTS / "pouvoir_predictif.csv")

# Figures
fig, ax = plt.subplots(1, 2, figsize=(15, 6))
heatmap(ax[0], C, "Corrélation entre types de features (train)")
heatmap(ax[1], r.corr(), "Corrélation des rendements entre secteurs (train)")
fig.tight_layout(); fig.savefig(FIG / "fig8_correlations.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), sharey=False)
for a, ic, titre in [(ax[0], ic_r, "avec le rendement du jour"),
                     (ax[1], ic_a, "avec l'amplitude |rendement| du jour")]:
    a.bar(types, ic.mean(), yerr=ic.std(), capsize=4, color="#4c78a8")
    a.axhline(0, color="k", lw=0.8); a.tick_params(axis="x", rotation=40)
    a.set_title(f"Corrélation des features {titre}\n(barres : écart entre secteurs)")
fig.tight_layout(); fig.savefig(FIG / "fig9_pouvoir_predictif.png", dpi=150); plt.close(fig)
print("\nFigures : fig8_correlations.png, fig9_pouvoir_predictif.png")