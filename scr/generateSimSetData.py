"""Create a CSV with random systems to simulate.

    uv run python scr/generateSimSets.py                 20 systems in systems.csv
    uv run python scr/generateSimSets.py --n 200 --out big.csv
"""
import argparse
import csv
from pathlib import Path

import numpy as np

MAX_BODIES = 4

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=20, help="number of systems")
parser.add_argument("--out", default="systems.csv")
args = parser.parse_args()

rng = np.random.default_rng()
path = Path(__file__).parent.parent / "data" / args.out
path.parent.mkdir(exist_ok=True)
with open(path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["system", "n_bodies", "sim_time", "seed"] + [f"m{i + 1}" for i in range(MAX_BODIES)])
    for system in range(args.n):
        n = int(rng.integers(2, MAX_BODIES + 1))
        masses = np.exp(rng.uniform(np.log(0.1), np.log(1.0), n))  # log-uniform, as in generateData
        writer.writerow(
            [system, n, round(rng.uniform(1, 10), 3), int(rng.integers(2**31))]
            + [round(m, 4) for m in masses] + [""] * (MAX_BODIES - n)
        )
print(f"Wrote {args.n} systems to {path}")