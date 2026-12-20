"""Chargement et inférence des agents (interface commune).

Un agent = un checkpoint Stable-Baselines3. Les différences entre algorithmes
(PPO/A2C/SAC) restent confinées ici : le reste de l'application ne voit que
predict_action() et predict_allocation().
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from .config import AGENTS, MODELS_DIR, AgentSpec


def softmax(a: np.ndarray) -> np.ndarray:
    """Même transformation que PortfolioEnv.step (dtype conservé)."""
    e = np.exp(a - np.max(a))
    return e / e.sum()


def cap_weights(w: np.ndarray, m: float) -> np.ndarray:
    """Plafonne les poids à m en redistribuant l'excédent au prorata (copie du _cap_weights du SAC)."""
    w = w.copy()
    for _ in range(len(w)):
        over = w > m + 1e-12
        if not over.any():
            break
        excess = (w[over] - m).sum()
        w[over] = m
        free = ~over & (w < m)
        base = w[free] + 1e-12
        w[free] += excess * base / base.sum()
    return w


def _algo_class(algo: str):
    # import différé : n'alourdit pas les modules qui n'ont pas besoin de torch
    import stable_baselines3 as sb3
    return {"PPO": sb3.PPO, "A2C": sb3.A2C, "SAC": sb3.SAC}[algo]


class RLAgent:
    def __init__(self, spec: AgentSpec, seed: int, model=None):
        self.spec, self.seed = spec, seed
        if model is None:
            path = MODELS_DIR / f"{spec.prefix}_seed{seed}.zip"
            if not path.exists():
                raise FileNotFoundError(f"Checkpoint introuvable : {path}")
            model = _algo_class(spec.algo).load(path, device="cpu")
        self.model = model

    @property
    def obs_dim(self) -> int:
        return int(self.model.observation_space.shape[0])

    def predict_action(self, obs: np.ndarray) -> np.ndarray:
        """Scores bruts de l'agent (déterministe), dans l'espace d'action de l'environnement."""
        return self.model.predict(obs, deterministic=True)[0]

    def action_to_weights(self, action: np.ndarray) -> np.ndarray:
        """Action -> poids cibles, selon la convention d'environnement de l'agent."""
        sp = self.spec
        if sp.temp == 1.0 and sp.max_w is None:
            return softmax(action)                      # PPO / A2C : identique à src/common.py
        a = sp.temp * np.asarray(action, dtype=np.float64)   # SAC : softmax(temp*action) + plafond
        e = np.exp(a - a.max())
        w = e / e.sum()
        return cap_weights(w, sp.max_w) if sp.max_w is not None else w

    def predict_allocation(self, obs: np.ndarray) -> np.ndarray:
        """Poids CIBLES. Le lissage 'smooth' est appliqué par le moteur."""
        return self.action_to_weights(self.predict_action(obs))


@lru_cache(maxsize=32)
def load_agent(key: str, seed: int = 0) -> RLAgent:
    return RLAgent(AGENTS[key], seed)


def predict_allocation(agent: RLAgent, observation: np.ndarray) -> np.ndarray:
    return agent.predict_allocation(observation)
