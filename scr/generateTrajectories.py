"""Simulate every run in data/simSet_forGit/<sim_set_name>.csv and save the trajectories to data/trajectory_local/<sim_set_name>.pkl.

The simulation settings come from the csv, change them in generateSimSet.py.
"""

from NBodySimulator import simulate_row
import pandas as pd
from pathlib import Path
from tqdm import tqdm

sim_set_name = "test_run"  # name of the csv file made by generateSimSet.py
output_dt = 0.02  # fixed time between saved states, this is the time step the GNN learns


### Function to simulate all runs of a simulation set
def generate_trajectories(name: str) -> Path:
    """Save a dataframe with the columns system, run and trajectory (Trajectory object). Load with pd.read_pickle."""

    path = Path(__file__).parent.parent / "data" / "simSet_forGit" / f"{name}.csv"

    # needs pandas >= 3.1.2 (see pyproject): older default parsers can change the last digit, which matters in chaotic systems
    sim_set = pd.read_csv(path)

    # shortcut: all trajectories are kept in memory, save in parts if a dataset no longer fits
    data = sim_set[["system", "run"]].copy()
    data["trajectory"] = [simulate_row(row, output_dt) for row in tqdm(sim_set.to_dict("records"), desc=name, unit="run")]

    path = path.parent.parent / "trajectory_local" / f"{name}.pkl"
    path.parent.mkdir(exist_ok=True)
    data.to_pickle(path)
    return path


#### Generate trajectories
print(f"Saved {generate_trajectories(sim_set_name)}")
