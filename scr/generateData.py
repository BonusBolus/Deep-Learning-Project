from NBodyPlotter import NBodyPlotter
from NBodySimulator import Body, NBodySimulator
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

#### --------------- DATA GENERATION SETTINGS ---------- #########
# N-body units (G = 1): dynamics depend only on mass ratios and energy, not absolute scale
N_bodies_min = 2
N_bodies_max = 4

#bodie range settings - no radius used
m_range = [0.1, 1.0]  # sampled log-uniform, ratio <= 10 keeps it learnable
position_range = ([-1, 1], [-1, 1])  # ([x_min,x_max],[y_min,y_max])
min_distance = 0.1  # min pairwise distance at t=0

#stability settings
virial_range = [0.25, 0.5]  # K/|U|; higher values eject bodies more often. Energy of the system at start.  Q < 0.5, cold collape, Q = 0.5, virial equilibrium. Q>1 explodes
r_eject = 5.0  # reject trajectories where a body leaves r > r_eject

#chaos settings, only used with perbuation=True
perbuation_size = 1e-4  # std of the noise: relative for masses, absolute for positions and velocities
chaos_threshold = 0.1  # chaos if the final positions of the 3 runs differ more than this. Pilot at sim_time 10: labels 0% of N=2, ~35% of N=3, ~90% of N=4

### Function to sample a system of bodies to simulate as training data
def sample_system(rng: np.random.Generator, G_var: float, softening: float) -> list[Body]:
    """Sample the initial conditions of one system: zero centre-of-mass position/velocity, virial ratio in virial_range."""
    
    #random uniform integer
    N = rng.integers(N_bodies_min, N_bodies_max + 1)
    # log-uniform: mass ratios spread evenly
    m = np.exp(rng.uniform(np.log(m_range[0]), np.log(m_range[1]), N))

    i, j = np.triu_indices(N, 1) #all pairwise indicies
    while True:  # resample positions until all pairs are >= min_distance apart
        pos = np.column_stack([rng.uniform(*position_range[0], N), rng.uniform(*position_range[1], N)]) #random starting positions
        if np.all(np.linalg.norm(pos[i] - pos[j], axis=1) >= min_distance):
            break
        
    #normal velocities, between [0,1]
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


### Function to simulate N_sim sampled systems and save them to one pickle in the data folder
def generate_data(data_name: str, G_var: float, softening: float, integrator: str, dt: float, sim_time_range: tuple, N_sim: int, perbuation: bool) -> Path:
    """Save one row per run to data/<data_name>_<date>_<time>.pkl and return its path.

    The trajectory column holds the Trajectory objects. Load with pd.read_pickle.
    The settings of the whole dataset (arguments and the constants above) are in the .attrs dict of the dataframe.

    With perbuation, every system is simulated 3 times (run 0, 1, 2), each with its own small perbuation.
    final_difference is the largest distance between the final positions of the same body in two runs,
    and chaos is True for all 3 runs if it exceeds chaos_threshold.
    """

    settings = {
        **locals(),  # all arguments of this function, must stay the first line
        "N_bodies_min": N_bodies_min,
        "N_bodies_max": N_bodies_max,
        "m_range": m_range,
        "position_range": position_range,
        "min_distance": min_distance,
        "virial_range": virial_range,
        "r_eject": r_eject,
        "perbuation_bool": perbuation,
        "perbuation_size": perbuation_size,
        "chaos_threshold": chaos_threshold
    }

    rng = np.random.default_rng() #no fixed seed: every call gives new systems
    rows = []
    system = 0
    progress = tqdm(total=N_sim, desc=data_name, unit="system")  # counts accepted systems only

    while system < N_sim:
        bodies = sample_system(rng, G_var, softening)
        sim_time = rng.uniform(*sim_time_range)
        
        if perbuation :
            starts = [perturb_system(rng, bodies) for _ in range(3)]  
        else:
            starts = [bodies]
        
        #print dt warning for first system
        if system == 0:
            if integrator in ("ias15", "bs"):
                print(f"WARNING: Running N-body sim with {integrator}: adaptive time step, first step dt = {dt}")
            
        runs = [
            NBodySimulator(start, verbose=False).run_sim(sim_time, integrator, dt, G_var, softening, verbose=False)
            for start in starts
        ]

        # a body was ejected in one of the runs: sample a new system instead
        if any(np.linalg.norm(run.positions, axis=2).max() > r_eject for run in runs):
            continue
        
        #### Advies op project proposal was om dit niet te doen
        # if perbuation:
        #     final = np.array([run.positions[-1] for run in runs]) #(run, body, xy)
        #     difference = np.linalg.norm(final[:, None] - final[None], axis=-1).max() #all pairs of runs   
        
        # In principe is er maar 1 run per system, want geen perbuation
        for r, run in enumerate(runs):
            row = {"system": system, "run": r, "trajectory": run}
            # if perbuation:
            #     row["final_difference"] = difference
            #     row["chaos"] = difference > chaos_threshold
            rows.append(row)

        system += 1
        progress.update()

    progress.close()

    path = Path(__file__).parent.parent / "data" / f"{data_name}_{datetime.now():%Y-%m-%d_%H-%M-%S}.pkl"
    path.parent.mkdir(exist_ok=True)
    # shortcut: all data is kept in memory until here, write per system if a dataset no longer fits
    data = pd.DataFrame(rows)
    data.attrs = settings
    data.to_pickle(path)
    
    return path


# Simulation parameters
sim_time = [1,10]  # a few crossing times; longer runs mostly eject a body
N_runs = 100
integrator = "ias15"
dt = 0.001
G_var = 1.0 #the gravitational constant
softening = 0.05 #Plummer softening: the pairwise force uses 1/(r² + ε²) instead of 1/r². That caps the force when two bodies get very close, which stops the huge accelerations and tiny time steps of near-collisions.
verbose = True

#### Generate data
path = generate_data(data_name="test_run", G_var=G_var, softening=softening, integrator = integrator, dt = dt, sim_time_range=sim_time, N_sim=N_runs, perbuation=False)

#Extract data run which converges to chaos
df = pd.read_pickle(path)
# Extract the run of the first system
run = df[df["system"] == 0]["trajectory"]


# NBodyPlotter().plot_trajectory(runs)
# NBodyPlotter().plot_errors(runs)
# NBodyPlotter().plot_trajectory_and_errors(runs)
NBodyPlotter().animate_trajectory_and_errors(run)



# bodies = sample_system(np.random.default_rng(0), G_var, softening)

# # Initialize simulator
# simulator = NBodySimulator(
#     bodies=bodies,
#     verbose=verbose
# )

# # Run simulation
# trajectory = simulator.run_sim(
#     sim_time=sim_time,
#     integrator=integrator,
#     dt=dt,
#     G_var=G_var,
#     softening=softening,
#     verbose=verbose
# )

# plotter = NBodyPlotter()
# # plotter.plot_trajectory(trajectory)
# ani = plotter.animate_trajectory_and_errors(
#     trajectory  
# )


# # Print simulation results
# print("\nSimulation completed!")
# print(f"Integrator: {trajectory.integrator}")
# print(f"Simulation time: {trajectory.sim_time}")
# print(f"Number of snapshots: {len(trajectory.times)}")
# print(f"Number of bodies: {len(trajectory.bodies)}")
