"""Let a trained GNN predict a random trajectory and animate it against the simulation.

Run neural.py first, it saves the trained model and the settings it was trained with.

    uv run python scr/neural_network/test.py
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neural import GNN, build_fully_connected_edges
from NBodyPlotter import NBodyPlotter  # after neural, that adds scr/ to the path

#### --------------- TEST SETTINGS ---------- #########
model_name = "first_test"  # trained model: neural_network_output/<model_name>.pt
sim_set_name = "first_test"  # trajectories to sample from: data/trajectory_local/<sim_set_name>.pkl
only_test_set = False  # only systems kept apart during training. False: all systems, for a set the model was not trained on
system = None  # None: random, or the number of one system (then only_test_set is not used)
max_frames = 300  # of the animation, the GNN still predicts every time step


### Function to predict a whole trajectory from only its first state, every step starts from the previous prediction
def rollout(model, trajectory):
    mass = np.array([[b.mass] for b in trajectory.bodies])
    start = np.concatenate([trajectory.positions[0], trajectory.velocities[0], mass], axis=1)
    x = torch.tensor(start, dtype=torch.float32)  # [N, 5]
    edge_index = build_fully_connected_edges(len(x))

    states = [x]
    with torch.no_grad():
        for _ in range(len(trajectory.times) - 1):
            states.append(model(states[-1], edge_index))

    states = torch.stack(states).numpy()  # [T, N, 5]
    return replace(
        trajectory, positions=states[..., 0:2], velocities=states[..., 2:4], integrator="GNN",
        energy_error=None, momentum_error=None, angular_momentum_error=None  # those belong to the simulation
    )


### Function to keep at most max_frames evenly spaced states, for a smooth animation
def thin(trajectory):
    step = int(np.ceil(len(trajectory.times) / max_frames))
    return replace(
        trajectory, times=trajectory.times[::step],
        positions=trajectory.positions[::step], velocities=trajectory.velocities[::step]
    )


#### Predict and animate
root = Path(__file__).parents[2]
settings = json.loads((root / "neural_network_output" / f"{model_name}_settings.json").read_text())  # of the training
data = pd.read_pickle(root / "data" / "trajectory_local" / f"{sim_set_name}.pkl")
if system is not None:
    data = data[data["system"] == system]
    assert len(data), f"system {system} is not in {sim_set_name}"
elif only_test_set:
    assert sim_set_name == settings["sim_set_name"], f"{model_name} was trained on another set, use only_test_set = False"
    data = data[data["system"].isin(settings["test_systems"])]
row = data.sample(1).iloc[0]
simulation = row["trajectory"]

dt = simulation.times[1] - simulation.times[0]
assert np.isclose(dt, settings["dt"]), f"{model_name} predicts steps of {settings['dt']}, but {sim_set_name} has steps of {dt}"

model = GNN(settings["hidden_dim"], settings["message_dim"])
model.load_state_dict(torch.load(root / "neural_network_output" / f"{model_name}.pt"))
prediction = rollout(model, simulation)

error = np.linalg.norm(prediction.positions - np.array(simulation.positions), axis=2).mean(axis=1)  # mean over bodies
print(f"System {row['system']}, run {row['run']}: {len(error) - 1} steps, t = {simulation.times[-1]:.2f}")
print(f"Mean position error: {error[len(error) // 2]:.3f} halfway, {error[-1]:.3f} at the end")

NBodyPlotter().animate_trajectory([thin(simulation), thin(prediction)], show_difference=True)
