"""Run train.py for both storable settings and several seeds, then tabulate the results.

Smoke test:  python sweep.py --seeds 2 --episodes 100
Full sweep:  python sweep.py --seeds 5
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_SCRIPT = "training2.py"   # change if your training script has another name

parser = argparse.ArgumentParser()
parser.add_argument("--seeds", type=int, default=5)
parser.add_argument("--episodes", type=int, default=3000)
args = parser.parse_args()

sweep_dir = Path("runs") / f"sweep_{args.episodes}ep"
rows = []

for storable_stat in (1, 2):
    for seed in range(args.seeds):
        out = sweep_dir / f"storable{storable_stat}_seed{seed}"
        if not (out / "summary.json").exists():          # finished runs are skipped
            print(f"running {out} ...", flush=True)
            out.mkdir(parents=True, exist_ok=True)
            with open(out / "log.txt", "w") as log:
                subprocess.run(
                    [sys.executable, TRAIN_SCRIPT, "--seed", str(seed),
                     "--storable-stat", str(storable_stat),
                     "--episodes", str(args.episodes), "--out", str(out)],
                    stdout=log, stderr=subprocess.STDOUT, check=True,
                    env={**os.environ, "MPLBACKEND": "Agg"})

        cfg = json.loads((out / "config.json").read_text())
        metrics = np.load(out / "episode_metrics.npz")
        ev = np.load(out / "eval_run0.npz")
        diff = ev["stats"] - cfg["agent"]["set_point"]
        s = storable_stat - 1            # index of the storable stat
        o = 1 - s                        # index of the other stat
        rows.append(dict(
            storable_stat=storable_stat,
            seed=seed,
            train_death_rate=metrics["ep_died"][-200:].mean(),
            eval_died=bool(ev["died"]),
            storable_surplus=np.maximum(diff[:, s], 0).mean(),
            other_deficit=np.maximum(-diff[:, o], 0).mean(),
        ))

table = pd.DataFrame(rows)
table.to_csv(sweep_dir / "results.csv", index=False)
print(table.to_string(index=False))
print()
print(table.drop(columns="seed").astype(float).groupby("storable_stat").agg(["mean", "std"]).T)
