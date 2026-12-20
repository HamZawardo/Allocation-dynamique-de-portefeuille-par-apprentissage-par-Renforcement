"""Crée data/features_winsor.csv (features winsorisées par MAD).
data/features.csv et data/returns.csv ne sont JAMAIS modifiés.

python scripts/make_winsor_data.py
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

K = 5.0   # fixé avant tout entraînement : médiane +/- 5 x MAD (échelle normale)

import numpy as np
import pandas as pd

f = pd.read_csv(DATA / "features.csv", parse_dates=["Dates"], index_col="Dates")
train = f.loc[:"1989"]

# Médiane et MAD calculées sur le TRAIN seulement
med = train.median()
mad = (train - med).abs().median() * 1.4826
mad = mad.replace(0, np.nan)          # colonne constante : on ne touche à rien

lo, hi = med - K * mad, med + K * mad
fw = f.clip(lower=lo, upper=hi, axis=1)

types = pd.Index([c.rsplit("_", 1)[0] for c in f.columns])
def part(df_ori, a, b):
    sel = df_ori.loc[a:b]
    bornes = ((sel < lo) | (sel > hi)).T.groupby(types).mean().T.mean()
    return (bornes * 100).round(2)

print(f"Part des valeurs bornées (K = {K}), en % :")
print(pd.DataFrame({"train 1926-1989": part(f, None, "1989"),
                    "val 1990-1999": part(f, "1990", "1999"),
                    "test 2000-2026": part(f, "2000", None)}))

fw.to_csv(DATA / "features_winsor.csv", index_label="Dates")
print("\nÉcrit : data/features_winsor.csv (features.csv inchangé)")