import rebound 
from dataclasses import dataclass

@dataclass
class Body:
    mass: float
    radius: float
    position: tuple[float, float]
    velocity: tuple[float, float]

### --- class to perform 1 N_body simulation --- ###
class NBodySimulator:
    
    # Init with list of all bodies
    def __init__(self, bodies: list, sim_time: float, dt: float, integrator: string, verbose: bool):
        
        self.bodies = bodies #list of all bodies [mass, radius, (x, y), (vx, vy)]
        self.sim_time = sim_time #how long sim will run [s]
        self.dt = dt #simulation time step [s]
        
        ### Conversion
        if integrator == "dynamic":
            print("Running dynamic integration, dt is not constant; final sim time might differ ")
            
        if integrator == "whfast":
            print
        
        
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
            
            
    def run_sim(self):
        
        self.sim.intergrate(self.sim_time)
        
    
    




# #generate simulator
# sim = rebound.Simulation()

# sim.add(m=1.)                # Central object
# # sim.add(m=1e-3, a=1., e=0.1) # Jupiter mass planet 
# sim.add(a=1.4, e=0.1)        # Massless test particle'


# sim.integrate(100.)

# for p in sim.particles:
#     print(p.x, p.y, p.z)
# for o in sim.orbits(): 
#     print(o)