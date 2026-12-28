"""Run once to create data/simSet_forGit/<sim_set_name>.csv: one row per run, with everything needed to recreate that run.

All settings are in this file. The sampling settings are saved next to the csv in <sim_set_name>_settings.json.
"""

from NBodySimulator import Body, Trajectory, simulate_row
import csv
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm

#### --------------- SIMULATION SET SETTINGS ---------- #########
sim_set_name = "first_test"  # name of the csv file
N_systems = 100  # accepted systems, with perbuation every system gives 3 runs
seed = 0  # same seed and settings give the same set, use another seed for e.g. a test set

# N-body units (G = 1): dynamics depend only on mass ratios and energy, not absolute scale
N_bodies_min = 3
N_bodies_max = 3

#bodie range settings - no radius used
m_range = [0.1, 1.0]  # sampled log-uniform, ratio <= 10 keeps it learnable
position_range = ([-1, 1], [-1, 1])  # ([x_min,x_max],[y_min,y_max])
min_distance = 0.1  # min pairwise distance at t=0
virial_range = [0.25, 0.5]  # K/|U|; higher values eject bodies more often. Energy of the system at start.  Q < 0.5, cold collape, Q = 0.5, virial equilibrium. Q>1 explodes

#simulation settings
sim_time_range = [1, 3]  # a few crossing times; longer runs mostly eject a body
integrator = "leapfrog"  # adaptive time step
dt = 0.001  # step size (ias15 only uses it as its first step), also the time between the saved states the GNN learns from
G_var = 1.0  #the gravitational constant
softening = 0.05  #Plummer softening: the pairwise force uses 1/(r² + ε²) instead of 1/r². That caps the force when two bodies get very close, which stops the huge accelerations and tiny time steps of near-collisions.

#stability settings: a system is resampled if one of its runs exceeds these
r_eject = 5.0  # a body leaves r > r_eject
max_energy_error = 1e-7  # relative. Pilot with ias15: below 3e-14, so this only catches broken runs. Raise it for leapfrog

#perbuation settings
perbuation = False  # True: 3 runs per system, each with its own small perbuation
perbuation_size = 1e-4  # std of the noise: relative for masses, absolute for positions and velocities


### Function to sample a system of N bodies to simulate as training data
def sample_system(rng: np.random.Generator, N: int) -> list[Body]:
    """Sample the initial conditions of one system: zero centre-of-mass position/velocity, virial ratio in virial_range."""

    # log-uniform: mass ratios spread evenly
    m = np.exp(rng.uniform(np.log(m_range[0]), np.log(m_range[1]), N))

    i, j = np.triu_indices(N, 1) #all pairwise indicies
    while True:  # resample positions until all pairs are >= min_distance apart
        pos = np.column_stack([rng.uniform(*position_range[0], N), rng.uniform(*position_range[1], N)]) #random starting positions
        if np.all(np.linalg.norm(pos[i] - pos[j], axis=1) >= min_distance):
            break

    vel = rng.normal(size=(N, 2))  # random directions, rescaled below

    #center off mass to orgin
    pos -= m @ pos / m.sum()
    vel -= m @ vel / m.sum()

    # rescale velocities so K/|U| hits the sampled virial ratio (softened potential, same as the simulator)
    K = 0.5 * np.sum(m * np.sum(vel**2, axis=1)) #energy of system

    U = -np.sum(G_var * m[i] * m[j] / np.sqrt(np.sum((pos[i] - pos[j])**2, axis=1) + softening**2)) #gravitational energy

    vel *= np.sqrt(rng.uniform(*virial_range) * abs(U) / K) #scale velocities to fit in viral range

    # self-check: zero total momentum and virial ratio inside virial_range
    #crash if not satifsfied, above would be then incorrect.
    assert np.allclose(m @ vel, 0.0, atol=1e-12)
    assert virial_range[0] <= 0.5 * np.sum(m * np.sum(vel**2, axis=1)) / abs(U) <= virial_range[1]

    # point masses: radius 0, softening handles close encounters
    return [Body(mass=mk, radius=0.0, position=tuple(pk), velocity=tuple(vk)) for mk, pk, vk in zip(m, pos, vel)]


### Function to slightly change all variables of a system
def perturb_system(rng: np.random.Generator, bodies: list[Body]) -> list[Body]:
    return [
        Body(
            mass=b.mass * (1 + perbuation_size * rng.normal()),
            radius=b.radius,
            position=tuple(b.position + perbuation_size * rng.normal(size=2)),
            velocity=tuple(b.velocity + perbuation_size * rng.normal(size=2))
        )
        for b in bodies
    ]


### Function to turn one run into a csv row, simulate_row in NBodySimulator.py reads it back
def run_to_row(system: int, run: int, bodies: list[Body], sim_time: float) -> dict:
    row = {
        "system": system, "run": run, "N": len(bodies), "sim_time": sim_time,
        "integrator": integrator, "dt": dt, "G_var": G_var, "softening": softening
    }
    for k, b in enumerate(bodies):
        row[f"m_{k}"] = b.mass
        row[f"x_{k}"], row[f"y_{k}"] = b.position
        row[f"vx_{k}"], row[f"vy_{k}"] = b.velocity
    return row


### Function to check a run: no ejected body and energy is conserved
def is_stable(trajectory: Trajectory) -> bool:
    return (
        np.linalg.norm(trajectory.positions, axis=2).max() <= r_eject
        and trajectory.energy_error.max() <= max_energy_error
    )


### Function to sample N_systems stable systems and save their runs to data/simSet_forGit/<name>.csv
def generate_sim_set(name: str) -> Path:
    path = Path(__file__).parent.parent / "data" / "simSet_forGit" / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)

    columns = ["system", "run", "N", "sim_time", "integrator", "dt", "G_var", "softening"]
    columns += [f"{c}_{k}" for k in range(N_bodies_max) for c in ("m", "x", "y", "vx", "vy")]

    rng = np.random.default_rng(seed)

    # mode "x" crashes if the csv already exists: never overwrite the ground truth of earlier data
    with open(path, "x", newline="") as file:
        path.with_name(f"{name}_settings.json").write_text(json.dumps({
            "N_systems": N_systems,
            "seed": seed,
            "N_bodies_min": N_bodies_min,
            "N_bodies_max": N_bodies_max,
            "m_range": m_range,
            "position_range": position_range,
            "min_distance": min_distance,
            "virial_range": virial_range,
            "sim_time_range": sim_time_range,
            "integrator": integrator,
            "dt": dt,
            "G_var": G_var,
            "softening": softening,
            "r_eject": r_eject,
            "max_energy_error": max_energy_error,
            "perbuation": perbuation,
            "perbuation_size": perbuation_size
        }, indent=4))

        writer = csv.DictWriter(file, columns)  # bodies that do not exist stay empty
        writer.writeheader()

        for system in tqdm(range(N_systems), desc=name, unit="system"):
            # drawn once per system: redrawing them after a rejection would favour short runs with few bodies
            N = rng.integers(N_bodies_min, N_bodies_max + 1)
            sim_time = rng.uniform(*sim_time_range)

            while True:  # resample the bodies until all runs are stable
                bodies = sample_system(rng, N)
                starts = [perturb_system(rng, bodies) for _ in range(3)] if perbuation else [bodies]
                rows = [run_to_row(system, run, start, sim_time) for run, start in enumerate(starts)]
                if all(is_stable(simulate_row(row)) for row in rows):
                    break

            writer.writerows(rows)

    return path


#### Generate simulation set
print(f"Saved {generate_sim_set(sim_set_name)}")
