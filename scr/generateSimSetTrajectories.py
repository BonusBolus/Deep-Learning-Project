"""Simulate every row of a CSV in parallel and save one .pkl in data/.

    uv run python scr/generateData.py systems.csv
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from NBodySimulator import Body, NBodySimulator

# same settings as generateData.py
G = 1.0
SOFTENING = 0.05
MIN_DISTANCE = 0.1
VIRIAL_RANGE = (0.25, 0.5)
R_EJECT = 5.0
MAX_TRIES = 100


def initial_bodies(rng, m):
    """Random positions and velocities for the given masses."""
    n = len(m)
    i, j = np.triu_indices(n, 1)
    while True:
        pos = rng.uniform(-1, 1, (n, 2))
        if np.all(np.linalg.norm(pos[i] - pos[j], axis=1) >= MIN_DISTANCE):
            break
    vel = rng.normal(size=(n, 2))
    pos -= m @ pos / m.sum()
    vel -= m @ vel / m.sum()
    K = 0.5 * np.sum(m * np.sum(vel**2, axis=1))
    U = -np.sum(G * m[i] * m[j] / np.sqrt(np.sum((pos[i] - pos[j])**2, axis=1) + SOFTENING**2))
    vel *= np.sqrt(rng.uniform(*VIRIAL_RANGE) * abs(U) / K)
    return [Body(float(mk), 0.0, tuple(pk), tuple(vk)) for mk, pk, vk in zip(m, pos, vel)]


def simulate(row):
    """One CSV row -> one output row, or None if a body is ejected on every try."""
    rng = np.random.default_rng(int(row["seed"]))
    m = np.array([row[f"m{i + 1}"] for i in range(int(row["n_bodies"]))], dtype=float)
    for _ in range(MAX_TRIES):
        simulator = NBodySimulator(initial_bodies(rng, m), verbose=False)
        trajectory = simulator.run_sim(row["sim_time"], "ias15", 0.001, G, SOFTENING, verbose=False)
        if np.linalg.norm(trajectory.positions, axis=2).max() <= R_EJECT:
            return {"system": int(row["system"]), "run": 0, "trajectory": trajectory}
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()

    rows = pd.read_csv(args.csv).to_dict("records")
    with ProcessPoolExecutor() as pool:  # one process per CPU core
        results = list(tqdm(pool.map(simulate, rows), total=len(rows), unit="system"))

    skipped = [int(row["system"]) for row, result in zip(rows, results) if result is None]
    data = pd.DataFrame([r for r in results if r is not None])
    data.attrs = {"source_csv": args.csv.name, "G_var": G, "softening": SOFTENING, "integrator": "ias15"}

    path = Path(__file__).parent.parent / "data" / f"{args.csv.stem}_{datetime.now():%Y-%m-%d_%H-%M-%S}.pkl"
    path.parent.mkdir(exist_ok=True)
    data.to_pickle(path)
    print(f"Saved {len(data)} systems to {path}")
    if skipped:
        print(f"Skipped (a body was always ejected): {skipped}")


if __name__ == "__main__":
    main()