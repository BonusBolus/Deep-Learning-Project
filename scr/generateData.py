from NBodySimulator import Body, NBodySimulator

#### --------------- DATA GENERATION SETTINGS ---------- #########
# N_bodies = 4
# m_range = [1e-4, 1e4] #kg
# r_range = [1e-3, 1e3] #m
# position_range = ([-1000,1000],[-1000,1000]) #m ([x_min,x_max],[y_min,y_max])
# velocity_range


# Define initial bodies
bodies = [
    Body(
        mass=1e-2,
        radius=0.1,
        position=(0.0, 0.0),
        velocity=(0.0, 0.0)
    ),
    Body(
        mass=1e-3,
        radius=0.01,
        position=(1.0, 0.0),
        velocity=(0.0, 1.0)
    ),
    Body(
        mass=1e-4,
        radius=0.01,
        position=(1.5, 0.0),
        velocity=(0.0, 0.8)
    )
]

# Simulation parameters
sim_time = 10.0
integrator = "whfast"
dt = 0.01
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

# simulator.plot_trajectory(trajectory)
simulator.animate_trajectory(
    trajectory,
    interval=2,
    trail_length=100
)


# Print simulation results
print("\nSimulation completed!")
print(f"Integrator: {trajectory.integrator}")
print(f"Simulation time: {trajectory.sim_time}")
print(f"Number of snapshots: {len(trajectory.times)}")
print(f"Number of bodies: {len(trajectory.bodies)}")

