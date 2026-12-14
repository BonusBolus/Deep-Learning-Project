from NBodyPlotter import NBodyPlotter
from NBodySimulator import Body, NBodySimulator

#### --------------- DATA GENERATION SETTINGS ---------- #########
N_bodies_max = 4
m_range = [1e-4, 1e4] #kg
r_range = [1e-3, 1e3] #m
position_range = ([-1000,1000],[-1000,1000]) #m ([x_min,x_max],[y_min,y_max])
velocity_range = ([-1000, 1000], [-1000, 1000]) #m ([vx_min, vx_max], [vy_min, vy_max])


# Define initial bodies
bodies = [
    Body(
        mass=1e3,
        radius=5,
        position=(0.0, 0.0),
        velocity=(0.0, 0.0)
    ),
    Body(
        mass=1e-2,
        radius=1,
        position=(100.0, 0.0),
        velocity=(0.0, 3.16)
    ),
    Body(
        mass=1e-2,
        radius=1,
        position=(0.0, 200.0),
        velocity=(-1.9, 0.0)
    )
]

# Simulation parameters
sim_time = 100.0
integrator = "leapfrog"
dt = 0.001
G_var = 1.0 
softening = 0.0
verbose = True

# Initialize simulator
simulator = NBodySimulator(
    bodies=bodies,
    verbose=verbose
)

# Run simulation
trajectory = simulator.run_sim(
    sim_time=sim_time,
    integrator=integrator,
    dt=dt,
    G_var=G_var,
    softening=softening,
    verbose=verbose
)

plotter = NBodyPlotter()
# plotter.plot_trajectory(trajectory)
ani = plotter.plot_trajectory_and_errors(
    trajectory  
)


# Print simulation results
print("\nSimulation completed!")
print(f"Integrator: {trajectory.integrator}")
print(f"Simulation time: {trajectory.sim_time}")
print(f"Number of snapshots: {len(trajectory.times)}")
print(f"Number of bodies: {len(trajectory.bodies)}")

