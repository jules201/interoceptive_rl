"""Parameter sweeps for the homeostatic modular agent.

Three tools, all built on run_configs():
  sweep(param, values)         one parameter, everything else at BASE   -> "what does lr do?"
  grid_search({p: [..], ..})   every combination of a few parameters
  random_search({p: spec, ..}) random samples of many parameters         -> "which ones matter?"

Every configuration is run with several seeds (RL results are noisy) and judged on a GREEDY
evaluation after training (no exploration, no learning), started at the set point.

Parameters are addressed as "section.name", e.g. "agent.lr", "agent.gamma", "train.eps_end".
The special key "grid_size" sets env AND agent together.

Results go to runs/sweeps/<timestamp>_<name>/ (results csv, plot, base config).
"""
import copy
import itertools
import json
import os
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from interoceptive_rl.Agent.old_version.agent import Agent
from env import GridWorld

# ----------------------------------------------------------------------------
# base config: same as train.py, but shorter so a sweep finishes in reasonable time
# ----------------------------------------------------------------------------
BASE = {
    "env":   dict(grid_size=5, n_stats=2, seed=0, episode_length=1000),
    "agent": dict(grid_size=5, n_stats=2, seed=0, lr=0.1, gamma=0.99,
                  n_bins=31, h_min=-12, h_max=12, enc_min=-3, enc_max=3, n=4, m=2,
                  stat_decrease_per_step=np.array([0.02, 0.02]),
                  stat_replenish_per_resource=np.array([0.4, 0.4]),
                  set_point=0.0, epsilon=0.9, boundary_penalty=0.01,
                  storable=[False, False], storable_reward=0.03),
    # explore=False reproduces your current train.py (training=False in the training loop).
    # With explore=False, eps_start / eps_end have NO effect, so don't sweep them then.
    "train": dict(n_episodes=1000, eps_start=1.0, eps_end=0.05, explore=False),
    "eval":  dict(n_eval_episodes=20),
}

LINKED = {"grid_size": [("env", "grid_size"), ("agent", "grid_size")]}

METRICS = ["eval_steps_frac",       # greedy eval: steps survived / episode_length   (higher = better)
           "eval_survived",         # greedy eval: fraction of episodes that did not die (higher)
           "eval_dev",              # greedy eval: mean |h - set point|               (lower)
           "train_death_last",      # last 100 training episodes: fraction ending in death (lower)
           "train_steps_frac_last"] # last 100 training episodes: steps survived / episode_length
RANK_BY = ["eval_steps_frac", "eval_dev"]   # sort: most steps first, ties broken by lower deviation


# ----------------------------------------------------------------------------
# config handling
# ----------------------------------------------------------------------------
def make_cfg(base, changes):
    """Copy of base with {"agent.lr": 0.05, ...} applied. Scalars broadcast onto array params."""
    cfg = copy.deepcopy(base)
    for key, value in changes.items():
        targets = LINKED.get(key) or [tuple(key.split(".", 1))]
        for section, name in targets:
            old = cfg[section][name]                      # KeyError here = typo in the parameter name
            v = value
            if isinstance(old, np.ndarray) and np.isscalar(v):
                v = np.full_like(old, v)                  # e.g. stat_decrease_per_step=0.03 -> [0.03, 0.03]
            cfg[section][name] = v
    return cfg


# ----------------------------------------------------------------------------
# one run = train + greedy eval (module-level so multiprocessing can pickle it)
# ----------------------------------------------------------------------------
def run_one(job):
    label, seed, cfg = job
    cfg = copy.deepcopy(cfg)
    cfg["env"]["seed"] = seed
    cfg["agent"]["seed"] = seed
    env = GridWorld(**cfg["env"])
    agent = Agent(env=env, **cfg["agent"])
    tr, ev = cfg["train"], cfg["eval"]
    n_ep, L, n_stats = tr["n_episodes"], env.episode_length, agent.n_stats

    # ---- training ----
    ep_len = np.zeros(n_ep, dtype=int)
    ep_died = np.zeros(n_ep, dtype=bool)
    for ep in range(n_ep):
        env.reset()
        agent.make_stats()
        loc = env.agent_pos.copy()
        agent.epsilon = max(tr["eps_end"],
                            tr["eps_start"] - (tr["eps_start"] - tr["eps_end"]) * ep / (0.5 * n_ep))
        for t in range(L):
            a = agent.select_action(loc, agent.stats, training=tr["explore"])
            loc_next, on_res, done = env.step(a)
            h_prev, rewards, dead, _ = agent.organism_step(on_res)
            agent.update_value_map(location=loc, stats_old=h_prev, stats_new=agent.stats,
                                   action=a, rewards=rewards, location_new=loc_next, done=dead)
            loc = loc_next
            if dead or done:
                break
        ep_len[ep], ep_died[ep] = t + 1, dead

    # ---- greedy evaluation, start at the set point ----
    steps, died, devs = [], [], []
    for _ in range(ev["n_eval_episodes"]):
        env.reset()
        agent.make_stats()
        agent.stats = np.full(n_stats, agent.set_point, dtype=float)
        loc = env.agent_pos.copy()
        dev_sum = np.zeros(n_stats)
        for t in range(L):
            a = agent.select_action(loc, agent.stats, training=False)
            loc, on_res, done = env.step(a)
            _, _, dead, _ = agent.organism_step(on_res)
            dev_sum += np.abs(agent.set_point - agent.stats)
            if dead or done:
                break
        steps.append(t + 1)
        died.append(dead)
        devs.append((dev_sum / (t + 1)).mean())

    w = min(100, n_ep)
    return dict(label=label, seed=seed,
                eval_steps_frac=float(np.mean(steps) / L),
                eval_survived=float(1 - np.mean(died)),
                eval_dev=float(np.mean(devs)),
                train_death_last=float(ep_died[-w:].mean()),
                train_steps_frac_last=float(ep_len[-w:].mean() / L),
                curve=ep_len)


# ----------------------------------------------------------------------------
# generic driver
# ----------------------------------------------------------------------------
def run_configs(configs, seeds, base, n_jobs, name):
    """configs: list of (label, changes_dict). Returns (runs_df, config_df, curves, run_dir)."""
    jobs = [(label, s, make_cfg(base, ch)) for label, ch in configs for s in seeds]
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 1)
    print(f"{len(configs)} configs x {len(seeds)} seeds = {len(jobs)} runs on {n_jobs} process(es)")

    if n_jobs == 1:
        results = [run_one(j) for j in jobs]
    else:
        with Pool(n_jobs) as pool:
            results = []
            for i, r in enumerate(pool.imap(run_one, jobs, chunksize=1), 1):
                results.append(r)
                print(f"  {i}/{len(jobs)} done", end="\r")
        print()

    curves = {}
    for label, _ in configs:
        curves[label] = np.mean([r["curve"] for r in results if r["label"] == label], axis=0)

    runs = pd.DataFrame([{k: v for k, v in r.items() if k != "curve"} for r in results])
    params = pd.DataFrame.from_dict({label: ch for label, ch in configs}, orient="index")
    g = runs.groupby("label", sort=False)
    cfg_df = g[METRICS].mean().join(g["eval_steps_frac"].std().fillna(0).rename("eval_steps_frac_std"))
    cfg_df = cfg_df.join(params).sort_values(RANK_BY, ascending=[False, True])

    run_dir = Path("runs") / "sweeps" / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{name}"
    run_dir.mkdir(parents=True)
    runs.to_csv(run_dir / "runs.csv", index=False)
    cfg_df.to_csv(run_dir / "configs.csv")
    with open(run_dir / "base_config.json", "w") as f:
        json.dump(base, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

    pd.set_option("display.width", 200)
    print(cfg_df.round(3).to_string())
    print(f"\nsaved to {run_dir}")
    return runs, cfg_df, curves, run_dir


# ----------------------------------------------------------------------------
# 1) one parameter
# ----------------------------------------------------------------------------
def plot_sweep(runs, curves, param, run_dir):
    labels = list(dict.fromkeys(runs["label"]))
    g = runs.groupby("label", sort=False)
    mean, std = g[METRICS].mean(), g[METRICS].std().fillna(0)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    panels = [("eval_steps_frac", "eval: steps survived / length (higher better)"),
              ("eval_dev", "eval: mean |h - set point| (lower better)"),
              ("train_death_last", "train, last 100 eps: fraction died (lower better)")]
    for a, (m, title) in zip(ax.flat[:3], panels):
        a.errorbar(x, mean.loc[labels, m], yerr=std.loc[labels, m], marker="o", capsize=3)
        a.set_xticks(x)
        a.set_xticklabels(labels, rotation=30)
        a.set_xlabel(param)
        a.set_title(title, fontsize=9)
    for l in labels:
        c = curves[l]
        w = min(50, len(c))
        ax.flat[3].plot(np.convolve(c, np.ones(w) / w, mode="valid"), label=l)
    ax.flat[3].set_title("training: steps survived (mean over seeds)", fontsize=9)
    ax.flat[3].set_xlabel("episode")
    ax.flat[3].legend(fontsize=7, title=param)
    fig.suptitle(f"sweep over {param}  (error bars = std over seeds)")
    fig.tight_layout()
    fig.savefig(run_dir / "sweep.png", dpi=150)


def sweep(param, values, seeds=(0, 1, 2), base=BASE, n_jobs=None, show=True):
    configs = [(str(v), {param: v}) for v in values]
    runs, cfg_df, curves, run_dir = run_configs(configs, seeds, base, n_jobs, name=param.replace(".", "-"))
    plot_sweep(runs, curves, param, run_dir)
    if show:
        plt.show()
    return cfg_df


# ----------------------------------------------------------------------------
# 2) a few parameters, all combinations
# ----------------------------------------------------------------------------
def grid_search(space, seeds=(0, 1, 2), base=BASE, n_jobs=None):
    keys = list(space)
    configs = []
    for combo in itertools.product(*space.values()):
        label = ", ".join(f"{k.split('.')[-1]}={v}" for k, v in zip(keys, combo))
        configs.append((label, dict(zip(keys, combo))))
    _, cfg_df, _, _ = run_configs(configs, seeds, base, n_jobs, name="grid")
    return cfg_df


# ----------------------------------------------------------------------------
# 3) many parameters, random samples  (+ which parameters matter?)
# ----------------------------------------------------------------------------
def _sample(spec, rng):
    kind = spec[0]
    if kind == "log":      # ("log", lo, hi): uniform on a log scale, for lr, step sizes, ...
        return float(np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2]))))
    if kind == "uniform":  # ("uniform", lo, hi)
        return float(rng.uniform(spec[1], spec[2]))
    if kind == "int":      # ("int", lo, hi) inclusive
        return int(rng.integers(spec[1], spec[2] + 1))
    if kind == "choice":   # ("choice", [a, b, c])
        return spec[1][int(rng.integers(len(spec[1])))]
    raise ValueError(f"unknown spec {spec}")


def random_search(space, n_samples=30, seeds=(0, 1), base=BASE, n_jobs=None, search_seed=123):
    rng = np.random.default_rng(search_seed)
    configs = [(f"rs{i:03d}", {k: _sample(s, rng) for k, s in space.items()}) for i in range(n_samples)]
    _, cfg_df, _, run_dir = run_configs(configs, seeds, base, n_jobs, name="random")

    # Spearman correlation of each parameter with the outcome: large |rho| = this parameter matters.
    # Rough guide only (needs ~30+ samples, and interactions are invisible to it).
    num = cfg_df[list(space)].apply(pd.to_numeric, errors="coerce").dropna(axis=1)
    imp = pd.DataFrame({m: num.corrwith(cfg_df[m], method="spearman") for m in ["eval_steps_frac", "eval_dev"]})
    imp = imp.reindex(imp["eval_steps_frac"].abs().sort_values(ascending=False).index)
    print("\nSpearman correlation with outcome (numeric parameters only):")
    print(imp.round(2).to_string())
    imp.to_csv(run_dir / "importance.csv")
    return cfg_df, imp


# ----------------------------------------------------------------------------
if __name__ == "__main__":      # this guard is required for multiprocessing on Windows / macOS
    # --- step 1: look at ONE parameter at a time (uncomment one) ---
    sweep("agent.lr", [0.01, 0.03, 0.1, 0.3])

    sweep("agent.n_bins", [10, 20, 30, 40, 60])   # width 0.6, 0.3, 0.2, 0.15, 0.1
    # sweep("agent.gamma", [0.9, 0.95, 0.99, 0.995])
    # sweep("train.eps_end", [0.0, 0.02, 0.05, 0.1, 0.2])
    # sweep("agent.n_bins", [10, 20, 30, 40])
    # sweep("agent.h_min", [-3, -6, -10, -15])
    # sweep("agent.storable_reward", [0.0, 0.01, 0.03, 0.1])
    # sweep("train.n_episodes", [500, 1000, 2000, 4000])     # is it just undertrained?

    # --- step 2: random search over the parameters that looked sensitive ---
    # random_search({
    #     "agent.lr":              ("log", 0.01, 0.5),
    #     "agent.gamma":           ("uniform", 0.9, 0.999),
    #     "agent.n_bins":          ("int", 10, 40),
    #     "train.eps_end":         ("log", 0.01, 0.2),
    #     "agent.storable_reward": ("log", 0.005, 0.1),
    # }, n_samples=40, seeds=(0, 1))

    # --- step 3: grid around the best region, more seeds ---
    # grid_search({"agent.lr": [0.05, 0.1, 0.2], "agent.gamma": [0.97, 0.99]}, seeds=(0, 1, 2, 3, 4))