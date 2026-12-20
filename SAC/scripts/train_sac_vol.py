import sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import gymnasium as gym

SEEDS = [0, 1, 2]
STEPS = 100_000
TAG = "sac_vol_s09"
KW = dict(cost=0.001, smooth=0.9, kappa=0.002, lam=10.0)   # meme protocole que PPO essai 2
SCALE = 100.0                                              # comme dans l'entrainement de l'ami


class Scale(gym.RewardWrapper):
    def reward(self, r):
        return r * SCALE


def train_one(args):
    seed, steps, save = args
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import SAC
    from common import (load_splits, select_features, PortfolioEnv, run_backtest,
                        sharpe, max_dd, MODELS)
    data = select_features(load_splits(), keep=("volatility",))
    Ftr, Rtr = data["train"]
    Fv, Rv = data["val"]
    env = Scale(PortfolioEnv(Ftr, Rtr, **KW))
    model = SAC("MlpPolicy", env, learning_rate=3e-4, buffer_size=100_000, learning_starts=1_000,
                batch_size=256, tau=0.005, gamma=0.99, train_freq=4, gradient_steps=1,
                ent_coef="auto", seed=seed, verbose=0, device="cpu")
    model.learn(total_timesteps=steps)
    if save:
        model.save(str(MODELS / f"{TAG}_seed{seed}"))
    x, t = run_backtest(model, Fv, Rv, **KW)
    return dict(seed=seed, Sharpe=sharpe(x), Rdt=x.mean() * 252, MaxDD=max_dd(x),
                Turnover_an=t.mean() * 252)


def main():
    test = len(sys.argv) > 1 and sys.argv[1] == "test"
    steps = 5000 if test else STEPS
    seeds = [0] if test else SEEDS
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=len(seeds)) as ex:
        rows = list(ex.map(train_one, [(s, steps, not test) for s in seeds]))
    dt = time.time() - t0
    if test:
        print(f"{dt:.0f} s pour {steps} pas -> environ {dt * STEPS / steps / 60:.1f} min pour {STEPS} pas (estimation pessimiste)")
        return
    from common import RESULTS
    df = pd.DataFrame(rows)
    print(f"\nDuree totale : {dt / 60:.1f} min")
    print("=== SAC, VALIDATION 1990-1999 (references : equal-weight 1,28 ; PPO essai 2 1,27) ===")
    print(df.round(3).to_string(index=False))
    print("\nMoyenne :")
    print(df.drop(columns="seed").mean().round(3).to_string())
    df.to_csv(RESULTS / "sac_val.csv", index=False)


if __name__ == "__main__":
    main()
