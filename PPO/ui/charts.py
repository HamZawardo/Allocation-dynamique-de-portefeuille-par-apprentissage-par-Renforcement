import numpy as np, pandas as pd, plotly.graph_objects as go
from .theme import COLORS, SECTOR_COLORS

BASE = dict(template="plotly_dark", paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
            margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.15),
            hovermode="x unified")


def _fig(title, ytitle=None, **kw):
    f = go.Figure()
    f.update_layout(**{**BASE, **kw}, title=title, yaxis_title=ytitle)
    return f


def growth(series: dict[str, pd.Series], title="Valeur du portefeuille (base 1)", log=False):
    f = _fig(title, yaxis_type="log" if log else "linear")
    for name, s in series.items():
        f.add_scatter(x=s.index, y=s.values, name=name, mode="lines",
                      line=dict(color=COLORS.get(name.split(" ·")[0].split(" (")[0], None), width=2))
    return f


def drawdown(returns: dict[str, pd.Series]):
    f = _fig("Drawdown")
    for name, r in returns.items():
        c = (1 + r).cumprod()
        f.add_scatter(x=c.index, y=(c / c.cummax() - 1).values, name=name, mode="lines")
    f.update_yaxes(tickformat=".0%")
    return f


def weights_area(W: pd.DataFrame, title="Allocation dans le temps", max_points=1500):
    if len(W) > max_points:
        W = W.iloc[:: int(np.ceil(len(W) / max_points))]
    f = _fig(title)
    for i, c in enumerate(W.columns):
        f.add_scatter(x=W.index, y=W[c].values, name=c, mode="lines", stackgroup="one",
                      line=dict(width=0.5, color=SECTOR_COLORS[i % 10]))
    f.update_yaxes(tickformat=".0%", range=[0, 1])
    return f


def weights_bars(before, target, executed):
    f = _fig("Poids par secteur : avant / cible / exécuté", barmode="group", hovermode="closest")
    f.add_bar(x=before.index, y=before.values, name="Avant (après dérive)", marker_color="#6B7785")
    f.add_bar(x=target.index, y=target.values, name="Cible de l'agent", marker_color="#F5A623")
    f.add_bar(x=executed.index, y=executed.values, name="Exécuté (lissé)", marker_color="#00D4AA")
    f.update_yaxes(tickformat=".0%")
    return f


def rolling_turnover(t: pd.Series, window=252):
    f = _fig(f"Turnover annualisé (glissant {window} j)")
    f.add_scatter(x=t.index, y=(t.rolling(window).mean() * 252).values, mode="lines",
                  line=dict(color="#00D4AA"), name="Turnover/an")
    return f


def metric_bars(df: pd.DataFrame, col: str, title: str, pct=False):
    f = _fig(title, hovermode="closest")
    f.add_bar(x=df.index, y=df[col], marker_color=[COLORS.get(i.split(" ·")[0], "#4F8BF9") for i in df.index],
              text=[f"{v:.1%}" if pct else f"{v:.2f}" for v in df[col]], textposition="outside")
    if pct:
        f.update_yaxes(tickformat=".0%")
    return f
