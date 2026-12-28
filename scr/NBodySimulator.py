import rebound 
import numpy as np

from dataclasses import dataclass

@dataclass
class Body:
    mass: float
    radius: float
    position: tuple[float, float]
    velocity: tuple[float, float]
    
    
### Data of trajectory data
@dataclass
class Trajectory:
    times: list[float]
    positions: list[list[tuple[float, float]]]
    velocities: list[list[tuple[float, float]]]
    
    bodies: list[Body]

    # Not necessarly needed for the NN output
    integrator: str | None = None
    dt: float | None = None
    sim_time: float | None = None
    
    #optionally the error calculation
    G_var: float | None = None
    softening: float | None = None
    energy_error: list[float] | None = None
    momentum_error: list[float] | None = None
    angular_momentum_error: list[float] | None = None
    

### --- class to perform 1 N_body simulation --- ###
class NBodySimulator:
    
    # Init with list of all bodies
    def __init__(self, bodies: list, verbose: bool):
        
        self.bodies = bodies #list of all bodies [mass, radius, (x, y), (vx, vy)]
        
        # Generate simulator
        self.sim = rebound.Simulation()
        
        #Loop to create all bodies
        for body in self.bodies:
            
            x, y = body.position
            vx, vy = body.velocity
            
            self.sim.add(m=body.mass, r=body.radius, x=x, y=y, vx=vx, vy=vy)
            
        if verbose:
            print("------------------------------------------------------------\n")
            print(f"Created REBOUND sim object with: {len(self.bodies)} bodies")
            
            
    def run_sim(self, sim_time: float, integrator: str, dt: float, G_var: float, softening: float, verbose: bool, output_dt: float | None = None) -> Trajectory:
        
        if integrator == "whfast" and softening != 0:
            raise ValueError("whfast ignores softening between the bodies and the first body, use leapfrog or ias15")

        ### Initialize data storage arrays
        initial_bodies = self.bodies.copy()
        self.times = []
        self.positions = []
        self.velocities = []

        #without output_dt, save every step of the integrator; thus also works for adaptive dt
        if output_dt is None:
            self.sim.heartbeat = self._heartbeat
        
        #Print sim integrator info
        self.sim.integrator = integrator
        self.sim.G = G_var
        self.sim.softening = softening
        self.sim.dt = dt    # adaptive integrators only use this as their first step
        
        if verbose:
            print("------------------------------------------------------------\n")
            if integrator in ("whfast", "leapfrog"):
                print(f"Running N-body sim with {integrator}: constant time step, dt = {dt}")
            elif integrator in ("ias15", "bs"):
                print(f"Running N-body sim with {integrator}: adaptive time step, first step dt = {dt}")
            else:
                print(f"Running N-body sim with {integrator}: dt = {dt}")

        if verbose:
            print("------------------------------------------------------------\n")
            print(f"Starting REBOUND sim for: {sim_time} seconds") 
        
        # Run sim
        if output_dt is None:
            self.sim.integrate(sim_time)
        else:
            #save at fixed times only, the integrator still picks its own steps in between
            for k in range(int(sim_time / output_dt + 1e-9) + 1):
                self.sim.integrate(k * output_dt)
                self._heartbeat(None)
        
        trajectory = Trajectory(
            times=self.times,
            positions=self.positions,
            velocities=self.velocities,
            integrator=integrator,
            dt=dt,
            sim_time=sim_time,
            bodies=initial_bodies
        )
        
        if verbose:
            print("------------------------------------------------------------\n")
            print(f"Sim finished, calculating errors with G:{G_var} and softening: {softening}")
        
        
        #based on the trajectory, immideatly calculate the errors and update trajectory
        trajectory = self.calculate_sim_error(trajectory, G_var, softening)
        
        return trajectory
        
    def calculate_sim_error(self, trajectory: Trajectory, G_var: float, softening: float):
        
        #the variables needed
        m = np.array([b.mass for b in trajectory.bodies]) #mass of each body
        q = np.array(trajectory.positions)      # (time, body, (x,y))
        v = np.array(trajectory.velocities) #(T, N, (vx,vy))
        p = m[:, None] * v #(T, N, (px, vx))

        # Energy: kinetic + potential, every pair once
        E = 0.5 * (p * v).sum(axis=(1, 2)) #sum p * v of each body at each T
        for i in range(len(m) - 1): #loop over all unique pairs of bodies 
            r2 = ((q[:, i + 1:] - q[:, i:i + 1])**2).sum(axis=2) #squared distance, for all timesteps, for all bodies after i
            E -= (G_var * m[i] * m[i + 1:] / np.sqrt(r2 + softening**2)).sum(axis=1) #gravitational potential energy, using softening and G

        P = p.sum(axis=1)                                           # linear momentum, sum off linear momentum of all bodies (time, xy)
        l = q[..., 0] * p[..., 1] - q[..., 1] * p[..., 0]           # cross product for angular momentum(time, body)
        L = l.sum(axis=1)                                             # sum of all angular

        # P and L are scaled by the sum of sizes per body: the total can be 0 (centre-of-mass frame)
        energy_error = np.abs(E - E[0]) / np.abs(E[0]) #
        momentum_error = np.linalg.norm(P - P[0], axis=1) / np.linalg.norm(p[0], axis=1).sum() #normalize by sum of magnitudes of ind body momenta at t0
        angular_momentum_error = np.abs(L - L[0]) / np.abs(l[0]).sum() #normalize by sum of angular magnitudes of ind body ang momenta at t0
        
        trajectory.G_var = G_var
        trajectory.softening = softening
        trajectory.energy_error = energy_error
        trajectory.momentum_error = momentum_error
        trajectory.angular_momentum_error = angular_momentum_error

        return trajectory
            
        
    def reset_sim(self):
        
        #reset sim to init state, to run again with different configuration

        self.sim = rebound.Simulation()

        for body in self.bodies:
            x, y = body.position
            vx, vy = body.velocity

            self.sim.add(
                m=body.mass,
                r=body.radius,
                x=x, y=y,
                vx=vx, vy=vy
            )
            
    
    def _heartbeat(self, sim_pointer):

        sim = self.sim

        self.times.append(sim.t)

        self.positions.append([
            (p.x, p.y) for p in sim.particles
        ])

        self.velocities.append([
            (p.vx, p.vy) for p in sim.particles
        ])


### Function to simulate one row of a simulation set csv (see generateSimSet.py)
def simulate_row(row: dict, output_dt: float | None = None) -> Trajectory:
    bodies = [
        Body(
            mass=row[f"m_{k}"],
            radius=0.0,
            position=(row[f"x_{k}"], row[f"y_{k}"]),
            velocity=(row[f"vx_{k}"], row[f"vy_{k}"])
        )
        for k in range(row["N"])
    ]
    return NBodySimulator(bodies, verbose=False).run_sim(
        row["sim_time"], row["integrator"], row["dt"], row["G_var"], row["softening"], verbose=False,
        output_dt=output_dt
    )
