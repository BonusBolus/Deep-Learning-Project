import rebound 
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from dataclasses import dataclass

### Plot style
# Colorblind-checked order; repeats after 8 bodies, the number next to a body still identifies it
BODY_COLORS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
FIELD_CMAP = LinearSegmentedColormap.from_list("field", ["#191919", "#7a7a7a"])
STYLE = {
    "figure.facecolor": "#191919",
    "axes.facecolor": "#191919",
    "axes.edgecolor": "#474747",
    "axes.labelcolor": "#9c9c9c",
    "axes.titlecolor": "#efefef",
    "text.color": "#efefef",
    "xtick.color": "#9c9c9c",
    "ytick.color": "#9c9c9c",
}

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
            
            
    def run_sim(self, sim_time: float, integrator: str, dt: float, G_var: float, softening: float, verbose: bool) -> Trajectory:
        
        ### Initialize data storage arrays
        initial_bodies = self.bodies.copy()
        self.times = []
        self.positions = []
        self.velocities = []

        #will be called on every step; thus also works for adaptive dt
        self.sim.heartbeat = self._heartbeat
        
        #Print sim integrator info
        self.sim.integrator = integrator
        
        if integrator == "dynamic":   
            if verbose:
                print("------------------------------------------------------------\n")
                print("Running N body sim with dynamic integration, dt is not constant; final sim time might differ ")
                
        if integrator == "whfast":
            self.sim.dt = dt
            if verbose:
                print("------------------------------------------------------------\n")
                print("Running N body sim with whfast integration, dt is constant")
                
        if verbose:
            print("------------------------------------------------------------\n")
            print(f"Starting REBOUND sim for: {sim_time} seconds") 
        
        # Run sim
        self.sim.integrate(sim_time)
        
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
        trajectory = self.calculate_sim_error(self, trajectory, G_var, softening)
        
        return trajectory
        
    def calculate_sim_error(self, trajectory: Trajectory, G_var: float, softening: float):
        
        #the conservation equations
        m = np.array([b.mass for b in trajectory.bodies])
        q = np.array(trajectory.positions)      # (time, body, xy)
        v = np.array(trajectory.velocities)
        p = m[:, None] * v

        # Energy: kinetic + potential, every pair once
        E = 0.5 * (p * v).sum(axis=(1, 2))
        for i in range(len(m) - 1):
            r2 = ((q[:, i + 1:] - q[:, i:i + 1])**2).sum(axis=2)
            E -= (G * m[i] * m[i + 1:] / np.sqrt(r2 + softening**2)).sum(axis=1)

        P = p.sum(axis=1)                                           # (time, xy)
        l = q[..., 0] * p[..., 1] - q[..., 1] * p[..., 0]           # (time, body)
        L = l.sum(axis=1)

        # P and L are scaled by the sum of sizes per body: the total can be 0 (centre-of-mass frame)
        energy_error = np.abs(E - E[0]) / np.abs(E[0])
        momentum_error = np.linalg.norm(P - P[0], axis=1) / np.linalg.norm(p[0], axis=1).sum()
        angular_momentum_error = np.abs(L - L[0]) / np.abs(l[0]).sum()
        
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

    ##### ALL CLAUDE PLOTTING FUNCTIONS ###
    
    def _gravity_field(self, positions, bodies, x, y):

        # Gravitational acceleration (gx, gy) at points x, y
        gx, gy = np.zeros_like(x), np.zeros_like(y)

        for (bx, by), body in zip(positions, bodies):
            dx, dy = bx - x, by - y
            # Inside a body: field of a uniform sphere, so it does not blow up at the centre
            r = np.maximum(np.hypot(dx, dy), body.radius or 1e-9)
            gx += self.sim.G * body.mass * dx / r**3
            gy += self.sim.G * body.mass * dy / r**3

        return gx, gy

    def _setup_figure(self, trajectory: Trajectory):

        # Shared by plot and animation. Returns fig, ax, colors and draw_state(frame),
        # which draws the field, bodies and velocities of one snapshot

        bodies = trajectory.bodies
        positions = np.array(trajectory.positions)      # (time, body, xy)
        velocities = np.array(trajectory.velocities)
        colors = [BODY_COLORS[i % len(BODY_COLORS)] for i in range(len(bodies))]

        fig, ax = plt.subplots(figsize=(11, 7.5), layout="compressed")

        # Square view around all trajectories
        low, high = positions.min(axis=(0, 1)), positions.max(axis=(0, 1))
        center = (low + high) / 2
        half = 0.7 * max(high - low) + max(b.radius for b in bodies) + 1e-6
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_aspect("equal")
        ax.set_xlabel("X position")
        ax.set_ylabel("Y position")
        ax.set_title(f"N-body simulation ({trajectory.integrator})", loc="left")

        # Field strength as background, field direction as small grey arrows
        def grid(n):
            offsets = ((np.arange(n) + 0.5) / n * 2 - 1) * half
            return np.meshgrid(center[0] + offsets, center[1] + offsets)

        fine, coarse = grid(150), grid(18)

        # Fixed color range over the whole run, so the animation does not flicker
        samples = np.linspace(0, len(positions) - 1, 20, dtype=int)
        strength = np.array([
            np.hypot(*self._gravity_field(positions[t], bodies, *fine)) for t in samples
        ])
        vmin = max(np.percentile(strength, 1), 1e-30)
        vmax = max(np.percentile(strength, 99.9), 10 * vmin)

        image = ax.imshow(
            strength[0], origin="lower", cmap=FIELD_CMAP, norm=LogNorm(vmin, vmax),
            extent=(*ax.get_xlim(), *ax.get_ylim()), interpolation="bilinear", zorder=0
        )
        field_arrows = ax.quiver(
            *coarse, *np.zeros((2, *coarse[0].shape)), color="#9c9c9c", alpha=0.45,
            pivot="mid", angles="xy", scale_units="xy", scale=15 / half,
            width=0.0015, zorder=1
        )
        fig.colorbar(image, ax=ax, shrink=0.6, label="Gravitational field strength |g|")

        # Disc = true radius, dot = mass (area on a log scale, so small bodies stay visible)
        masses = np.array([b.mass for b in bodies], dtype=float)
        relative = np.log10(np.maximum(masses / (masses.max() or 1), 1e-4)) / 4 + 1
        dots = ax.scatter(
            *positions[0].T, s=70 + 130 * relative, c=colors,
            edgecolors=STYLE["axes.facecolor"], linewidths=1.5, zorder=5
        )
        discs = [
            ax.add_patch(Circle(p, b.radius, facecolor=c, edgecolor=c, alpha=0.35, zorder=3))
            for p, b, c in zip(positions[0], bodies, colors)
        ]
        names = [
            ax.annotate(
                str(i), p, xytext=(9, 9), textcoords="offset points",
                fontweight="bold", clip_on=True, zorder=7
            )
            for i, p in enumerate(positions[0])
        ]

        # Velocity arrows: the fastest speed of the run spans 12.5% of the view
        top_speed = np.hypot(velocities[..., 0], velocities[..., 1]).max() or 1.0
        arrows = ax.quiver(
            *positions[0].T, *velocities[0].T, color=colors, angles="xy",
            scale_units="xy", scale=top_speed / (0.25 * half), width=0.005, zorder=6
        )
        ax.quiverkey(
            arrows, 0.85, 1.025, top_speed, f"velocity {top_speed:.2g}",
            labelpos="E", color=STYLE["text.color"]
        )

        time_text = ax.text(0.02, 0.96, "", transform=ax.transAxes, zorder=7, bbox={"facecolor": "#191919", "edgecolor": "none"})

        # Legend outside the axes, the animated background would be drawn over it
        fig.legend(
            handles=[
                Line2D([], [], color=c, marker="o", label=f"Body {i}:  m = {b.mass:.3g},  r = {b.radius:.3g}")
                for i, (b, c) in enumerate(zip(bodies, colors))
            ],
            loc="outside right upper", frameon=False,
            title="dot size = mass (log)\nshaded disc = true radius", alignment="left"
        )

        def draw_state(frame):

            image.set_data(np.maximum(
                np.hypot(*self._gravity_field(positions[frame], bodies, *fine)), vmin
            ))

            gx, gy = self._gravity_field(positions[frame], bodies, *coarse)
            g = np.maximum(np.hypot(gx, gy), 1e-30)
            field_arrows.set_UVC(gx / g, gy / g)

            dots.set_offsets(positions[frame])
            arrows.set_offsets(positions[frame])
            arrows.set_UVC(*velocities[frame].T)
            for disc, name, position in zip(discs, names, positions[frame]):
                disc.center = position
                name.xy = position

            time_text.set_text(f"t = {trajectory.times[frame]:.2f}")

            return [image, field_arrows, *discs, dots, arrows, *names, time_text]

        return fig, ax, colors, draw_state

    @plt.rc_context(STYLE)
    def plot_trajectory(self, trajectory: Trajectory):

        _, ax, colors, draw_state = self._setup_figure(trajectory)
        positions = np.array(trajectory.positions)

        for i, color in enumerate(colors):

            ax.plot(*positions[:, i].T, color=color, linewidth=1.5, alpha=0.8, zorder=2)

            # Hollow marker = initial position
            ax.scatter(*positions[0, i], s=50, facecolors="none", edgecolors=color, linewidths=1.5, zorder=4)

        # Bodies, velocities and field at the final time
        draw_state(-1)
        ax.set_title("hollow marker = start", loc="center", fontsize=9)

        plt.show()

    @plt.rc_context(STYLE)
    def animate_trajectory(self, trajectory: Trajectory, interval: int = 20, trail_length: int = 100):

        fig, ax, colors, draw_state = self._setup_figure(trajectory)
        positions = np.array(trajectory.positions)

        trails = [ax.add_collection(LineCollection([], linewidths=2, zorder=2), autolim=False) for _ in colors]

        def update(frame):

            recent = positions[max(0, frame - trail_length):frame + 1]

            for i, (trail, color) in enumerate(zip(trails, colors)):

                # One segment per step, so the tail can fade out
                trail.set_segments(np.stack([recent[:-1, i], recent[1:, i]], axis=1))
                trail.set_color([to_rgba(color, a) for a in np.linspace(0, 1, len(recent) - 1)])

            return trails + draw_state(frame)

        ani = FuncAnimation(
            fig,
            update,
            frames=len(positions),
            interval=interval,
            blit=True,
            repeat=False
        )

        plt.show()

        return ani