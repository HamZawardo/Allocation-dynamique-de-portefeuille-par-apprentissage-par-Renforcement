import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from common import DATA

f = pd.read_csv(DATA / "features.csv", parse_dates=["Dates"], index_col="Dates")
r = pd.read_csv(DATA / "returns.csv",  parse_dates=["Dates"], index_col="Dates")

secteurs = list(r.columns)
types = list(dict.fromkeys(c.rsplit("_", 1)[0] for c in f.columns))

for t_name in types:
    cols = [f"{t_name}_{s}" for s in secteurs if f"{t_name}_{s}" in f.columns]
    c_contemp = np.mean([f[c].corr(r[s]) for c, s in zip(cols, secteurs)])
    c_lead    = np.mean([f[c].corr(r[s].shift(-1)) for c, s in zip(cols, secteurs)])
    print(f"{t_name:18s} | corr(F[t], R[t]) = {c_contemp:+.4f} | corr(F[t], R[t+1]) = {c_lead:+.4f}")