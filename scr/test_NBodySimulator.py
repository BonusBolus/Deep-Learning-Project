import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from NBodyPlotter import NBodyPlotter
from NBodySimulator import Body, NBodySimulator, Trajectory

BODIES = [
    Body(mass=1.0, radius=0.1, position=(0.0, 0.0), velocity=(0.0, 0.0)),
    Body(mass=0.0, radius=0.0, position=(1.0, 0.0), velocity=(0.0, 1.0)),
]


def test_gravity_field():
    trajectory = Trajectory(times=[], positions=[], velocities=[], bodies=BODIES)
    gx, gy = NBodyPlotter()._gravity_field(trajectory, [(0, 0), (1, 0)], np.array([2.0, 0.05, 0.0]), np.zeros(3))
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


def two_runs():
    # Same start, different integrator and time steps
    bodies = [Body(1.0, 0.1, (0.0, 0.0), (0.0, 0.0)), Body(0.5, 0.0, (1.0, 0.0), (0.0, 1.0))]
    return [
        run(NBodySimulator(bodies, verbose=False), integrator="ias15"),
        run(NBodySimulator(bodies, verbose=False), integrator="leapfrog", dt=0.03),
    ]


@pytest.mark.parametrize("compare", [False, True])
def test_plots_run(compare):
    plotter = NBodyPlotter()
    runs = two_runs()
    data, options = (runs, {"show_difference": True}) if compare else (runs[0], {})
    for center_of_mass in [False, True]:
        plotter.plot_trajectory(data, center_of_mass=center_of_mass, **options)
        play(plotter.animate_trajectory(data, center_of_mass=center_of_mass, **options))
        plotter.plot_trajectory_and_errors(data, center_of_mass=center_of_mass, **options)
        play(plotter.animate_trajectory_and_errors(data, center_of_mass=center_of_mass, **options))
        plt.close("all")
    plotter.plot_errors(data, **options)
    play(plotter.animate_errors(data, **options))
    plt.close("all")


def test_error_selection():
    plotter, trajectory = NBodyPlotter(), two_runs()[0]
    plotter.plot_errors(trajectory, momentum=False)
    assert [ax.get_title(loc="left") for ax in plt.gcf().axes] == [
        "Relative energy error", "Relative angular momentum error"
    ]
    plt.close("all")
    with pytest.raises(ValueError, match="at least one error"):
        plotter.plot_errors(trajectory, energy=False, momentum=False, angular_momentum=False)
    trajectory.energy_error = None
    with pytest.raises(ValueError, match="calculate_sim_error"):
        plotter.plot_errors(trajectory)
    plt.close("all")


def test_animated_errors_grow():
    trajectory = two_runs()[1]
    ani = NBodyPlotter().animate_errors(trajectory)
    line = plt.gcf().axes[0].lines[0]
    ani._func(3)
    assert len(line.get_xdata()) == 4
    ani._func(len(trajectory.times) - 1)
    np.testing.assert_array_equal(line.get_ydata(), trajectory.energy_error)
    ani._draw_was_started = True
    plt.close("all")


def test_difference_needs_matching_trajectories():
    runs = two_runs()
    with pytest.raises(ValueError, match="at least two"):
        NBodyPlotter().plot_trajectory(runs[0], show_difference=True)
    runs[1].bodies = runs[1].bodies[:1]
    with pytest.raises(ValueError, match="same number"):
        NBodyPlotter().plot_trajectory(runs, show_difference=True)


def test_interpolation():
    # Circular orbit, sampled at other times and over a shorter range than the reference
    def circle(times):
        t = np.array(times)
        return Trajectory(
            times=times, positions=np.stack([np.cos(t), np.sin(t)], axis=1)[:, None],
            velocities=np.stack([-np.sin(t), np.cos(t)], axis=1)[:, None], bodies=BODIES[:1]
        )
    reference, other = NBodyPlotter()._on_reference_times([circle(np.linspace(0, 2, 101)), circle(np.linspace(0, 1, 31))])
    assert reference.times[-1] == other.times[-1] == 1
    np.testing.assert_allclose(other.positions, reference.positions, atol=1e-8)     # linear: 1.4e-4
    np.testing.assert_allclose(other.velocities, reference.velocities, atol=1e-6)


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


def test_dt_and_whfast_softening():
    steps = [len(run(NBodySimulator(BODIES, verbose=False), integrator="leapfrog", dt=dt).times) for dt in (0.1, 0.05)]
    assert steps[1] > steps[0]
    with pytest.raises(ValueError, match="whfast"):
        run(NBodySimulator(BODIES, verbose=False), softening=0.1)


def test_center_of_mass_frame():
    bodies = [Body(1.0, 0.0, (0.0, 0.0), (0.0, 0.0)), Body(3.0, 0.0, (4.0, 0.0), (0.0, 4.0))]
    trajectory = run(NBodySimulator(bodies, verbose=False))
    moved = Trajectory(trajectory.times, np.array(trajectory.positions) + 1, trajectory.velocities, bodies)
    shifted, other = NBodyPlotter()._center_of_mass_frame([trajectory, moved])
    np.testing.assert_allclose(shifted.positions[0], [(-3, 0), (1, 0)])
    np.testing.assert_allclose(shifted.velocities[0], [(0, -3), (0, 1)])
    np.testing.assert_allclose(np.average(shifted.positions, axis=1, weights=[1, 3]), 0, atol=1e-12)
    # Shifts with the reference, so its own offset stays visible
    np.testing.assert_allclose(other.positions - shifted.positions, 1)
