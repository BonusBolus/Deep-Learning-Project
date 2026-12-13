import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from NBodySimulator import Body, NBodySimulator, Trajectory

BODIES = [
    Body(mass=1.0, radius=0.1, position=(0.0, 0.0), velocity=(0.0, 0.0)),
    Body(mass=0.0, radius=0.0, position=(1.0, 0.0), velocity=(0.0, 1.0)),
]


def test_gravity_field():
    sim = NBodySimulator(BODIES, verbose=False)
    gx, gy = sim._gravity_field([(0, 0), (1, 0)], BODIES, np.array([2.0, 0.05, 0.0]), np.zeros(3))
    # outside: -GM/r^2, inside: -GMr/R^3, centre: 0
    np.testing.assert_allclose(gx, [-0.25, -50.0, 0.0])
    np.testing.assert_allclose(gy, 0)


def run(sim, **settings):
    settings = {"sim_time": 0.5, "integrator": "whfast", "dt": 0.1, "G_var": 1.0, "softening": 0.0, **settings}
    return sim.run_sim(**settings, verbose=False)


def play(ani):
    for frame in range(ani._save_count):
        ani._func(frame)
    ani._draw_was_started = True


def test_plots_run():
    sim = NBodySimulator(BODIES, verbose=False)
    trajectory = run(sim)
    sim.plot_trajectory(trajectory)
    play(sim.animate_trajectory(trajectory))
    play(sim.animate_trajectory(trajectory, center_of_mass=True))
    for errors in ["all", "energy", "momentum", "angular_momentum"]:
        sim.plot_errors(trajectory, errors)
        assert len(plt.gca().lines) == (3 if errors == "all" else 1)
        play(sim.animate_trajectory_and_errors(trajectory, errors))
        plt.close("all")
    with pytest.raises(ValueError):
        sim.plot_errors(trajectory, "speed")


def test_errors():
    bodies = [Body(1.0, 0.0, (0.0, 0.0), (0.0, 0.0)), Body(2.0, 0.0, (3.0, 0.0), (0.0, 1.0))]
    # Body 1 doubles its speed. With softening 4: V = -2/5, so E = 0.6 -> 3.6, P = 2 -> 4, L = 6 -> 12
    trajectory = Trajectory(
        times=[0.0, 1.0], positions=[[(0.0, 0.0), (3.0, 0.0)]] * 2,
        velocities=[[(0.0, 0.0), (0.0, 1.0)], [(0.0, 0.0), (0.0, 2.0)]], bodies=bodies
    )
    NBodySimulator(bodies, verbose=False).calculate_sim_error(trajectory, G_var=1.0, softening=4.0)
    np.testing.assert_allclose(trajectory.energy_error, [0, 5])
    np.testing.assert_allclose(trajectory.momentum_error, [0, 1])
    np.testing.assert_allclose(trajectory.angular_momentum_error, [0, 1])


def test_G_and_softening_reach_rebound():
    bodies = [Body(1.0, 0.0, (0.0, 0.0), (0.0, 0.0)), Body(0.5, 0.0, (1.0, 0.0), (0.0, 1.0))]
    trajectory = run(NBodySimulator(bodies, verbose=False), integrator="ias15", G_var=2.0, softening=0.3)
    assert max(trajectory.energy_error) < 1e-12


def test_center_of_mass_frame():
    bodies = [Body(1.0, 0.0, (0.0, 0.0), (0.0, 0.0)), Body(3.0, 0.0, (4.0, 0.0), (0.0, 4.0))]
    sim = NBodySimulator(bodies, verbose=False)
    shifted = sim._center_of_mass_frame(run(sim))
    np.testing.assert_allclose(shifted.positions[0], [(-3, 0), (1, 0)])
    np.testing.assert_allclose(shifted.velocities[0], [(0, -3), (0, 1)])
    np.testing.assert_allclose(np.average(shifted.positions, axis=1, weights=[1, 3]), 0, atol=1e-12)
