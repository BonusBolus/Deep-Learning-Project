from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from NBodySimulator import Trajectory

### Plot style
# Colorblind-checked order; repeats after 8 bodies, the number next to a body still identifies it
BODY_COLORS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
# One line style per trajectory, the first (solid) is the reference
LINE_STYLES = ["-", "--", ":", "-."]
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


### --- class to plot, animate and compare trajectories --- ###
class NBodyPlotter:

    # Every function takes one Trajectory or a list of them. The first one is the reference:
    # it sets the time steps, the field background and what the differences are measured against

    def plot_trajectory(self, trajectories, center_of_mass: bool = False, show_difference: bool = False):

        self._draw(trajectories, True, [], center_of_mass, show_difference)

    def animate_trajectory(self, trajectories, interval: int = 20, trail_length: int = 100,
                           center_of_mass: bool = False, show_difference: bool = False):

        return self._draw(trajectories, True, [], center_of_mass, show_difference, interval, trail_length)

    def plot_errors(self, trajectories, energy: bool = True, momentum: bool = True,
                    angular_momentum: bool = True, show_difference: bool = False):

        errors = self._selected_errors(energy, momentum, angular_momentum)
        self._draw(trajectories, False, errors, False, show_difference)

    def animate_errors(self, trajectories, energy: bool = True, momentum: bool = True,
                       angular_momentum: bool = True, interval: int = 20, show_difference: bool = False):

        errors = self._selected_errors(energy, momentum, angular_momentum)
        return self._draw(trajectories, False, errors, False, show_difference, interval)

    def plot_trajectory_and_errors(self, trajectories, energy: bool = True, momentum: bool = True,
                                   angular_momentum: bool = True, center_of_mass: bool = False,
                                   show_difference: bool = False):

        errors = self._selected_errors(energy, momentum, angular_momentum)
        self._draw(trajectories, True, errors, center_of_mass, show_difference)

    def animate_trajectory_and_errors(self, trajectories, energy: bool = True, momentum: bool = True,
                                      angular_momentum: bool = True, interval: int = 20, trail_length: int = 100,
                                      center_of_mass: bool = False, show_difference: bool = False):

        errors = self._selected_errors(energy, momentum, angular_momentum)
        return self._draw(trajectories, True, errors, center_of_mass, show_difference, interval, trail_length)

    ### --- data preparation --- ###

    def _selected_errors(self, energy, momentum, angular_momentum):

        selected = {"energy": energy, "momentum": momentum, "angular momentum": angular_momentum}
        errors = [name for name, show in selected.items() if show]

        if not errors:
            raise ValueError("Select at least one error: energy, momentum or angular_momentum")

        return errors

    def _on_reference_times(self, trajectories):

        # Copies of all trajectories at the time steps of the first one, over the time range they share.
        # Cubic (Hermite) interpolation: a linear one is off by ~a*dt^2/8, more than the integrator errors

        times = np.array(trajectories[0].times)
        start, end = max(t.times[0] for t in trajectories), min(t.times[-1] for t in trajectories)
        shared = (times >= start) & (times <= end)

        if not shared.any():
            raise ValueError("The trajectories have no time range in common")

        times = times[shared]
        result = [replace(
            trajectories[0], times=times,
            positions=np.array(trajectories[0].positions)[shared],
            velocities=np.array(trajectories[0].velocities)[shared]
        )]

        for trajectory in trajectories[1:]:
            t, q, v = (np.array(a) for a in (trajectory.times, trajectory.positions, trajectory.velocities))
            i = np.clip(np.searchsorted(t, times, side="right") - 1, 0, len(t) - 2)
            h = (t[i + 1] - t[i])[:, None, None]
            s = (times - t[i])[:, None, None] / h
            q0, q1, v0, v1 = q[i], q[i + 1], v[i], v[i + 1]

            result.append(replace(
                trajectory, times=times,
                positions=(2*s**3 - 3*s**2 + 1) * q0 + (3*s**2 - 2*s**3) * q1
                          + h * ((s**3 - 2*s**2 + s) * v0 + (s**3 - s**2) * v1),
                velocities=(6*s**2 - 6*s) * (q0 - q1) / h + (3*s**2 - 4*s + 1) * v0 + (3*s**2 - 2*s) * v1
            ))

        return result

    def _center_of_mass_frame(self, trajectories):

        # All shift with the reference (same time steps needed), so drift of the others stays visible
        reference = trajectories[0]
        masses = [b.mass for b in reference.bodies]
        center = np.average(reference.positions, axis=1, weights=masses)[:, None]
        speed = np.average(reference.velocities, axis=1, weights=masses)[:, None]

        return [
            replace(t, positions=np.array(t.positions) - center, velocities=np.array(t.velocities) - speed)
            for t in trajectories
        ]

    def _gravity_field(self, trajectory: Trajectory, positions, x, y):

        # Gravitational acceleration (gx, gy) at points x, y
        gx, gy = np.zeros_like(x), np.zeros_like(y)
        G = 1.0 if trajectory.G_var is None else trajectory.G_var

        for (bx, by), body in zip(positions, trajectory.bodies):
            dx, dy = bx - x, by - y
            # Inside a body: field of a uniform sphere, so it does not blow up at the centre
            r = np.maximum(np.hypot(dx, dy), body.radius or 1e-9)
            r = np.hypot(r, trajectory.softening or 0)
            gx += G * body.mass * dx / r**3
            gy += G * body.mass * dy / r**3

        return gx, gy

    ### --- drawing --- ###

    @plt.rc_context(STYLE)
    def _draw(self, trajectories, show_trajectory, errors, center_of_mass, show_difference,
              interval=None, trail_length=100):

        # Draws every plot and animation; interval = None gives a static plot

        if isinstance(trajectories, Trajectory):
            trajectories = [trajectories]

        if show_difference and len(trajectories) < 2:
            raise ValueError("show_difference needs at least two trajectories")
        if show_difference and len({len(t.bodies) for t in trajectories}) > 1:
            raise ValueError("show_difference needs trajectories with the same number of bodies")

        animated = interval is not None
        aligned = self._on_reference_times(trajectories) if show_trajectory or show_difference or animated else None

        # Trajectory left, errors right, differences below
        columns = show_trajectory + bool(errors)
        fig = plt.figure(
            figsize=(16 if columns == 2 else 11, 10 if show_difference else 7.5),
            layout="constrained" if errors or show_difference else "compressed"
        )
        if columns == 1 and show_trajectory:
            # matplotlib cuts off the y label of a lone square plot, so reserve a left margin
            fig.get_layout_engine().set(rect=(0.04, 0, 0.96, 1))
        rows = fig.add_gridspec(1 + show_difference, 1, height_ratios=[3, 1][:1 + show_difference])
        top = rows[0].subgridspec(1, columns)

        curves = []     # (line, times, values) of every line over time
        if errors:
            error_axes = top[-1].subgridspec(len(errors), 1).subplots(sharex=True, squeeze=False)[:, 0]
            curves += self._draw_errors(error_axes, trajectories, errors)
        if show_difference:
            curves += self._draw_differences(rows[1].subgridspec(1, 2).subplots(), aligned)

        # Freeze the limits on the full curves, the animation starts with empty ones
        for ax in {line.axes for line, _, _ in curves}:
            ax.set_xlim(ax.get_xlim())
            ax.set_ylim(ax.get_ylim())

        if show_trajectory:
            views = self._center_of_mass_frame(aligned) if center_of_mass else aligned
            draw_state = self._draw_trajectory(
                fig, fig.add_subplot(top[0]), views, center_of_mass, trail_length if animated else None
            )
        self._draw_legend(fig, trajectories, show_trajectory, show_difference)

        if not animated:
            plt.show()
            return None

        times = aligned[0].times

        def update(frame):

            for line, t, values in curves:
                shown = t <= times[frame]
                line.set_data(t[shown], values[shown])

            return [line for line, _, _ in curves] + (draw_state(frame) if show_trajectory else [])

        ani = FuncAnimation(
            fig,
            update,
            frames=len(times),
            interval=interval,
            blit=True,
            repeat=False
        )

        plt.show()

        return ani

    def _format_time_axis(self, ax, title):

        ax.set_yscale("log", nonpositive="mask")
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(color="#474747", linewidth=0.5, alpha=0.6)

        # A log axis cannot show 0, so do not leave the reader with an unexplained empty panel
        if not any((np.asarray(line.get_ydata()) > 0).any() for line in ax.lines):
            ax.text(0.5, 0.5, "all values are 0 or undefined", transform=ax.transAxes, ha="center", va="center")

    def _draw_errors(self, axes, trajectories, errors):

        curves = []

        for ax, name in zip(axes, errors):
            for n, trajectory in enumerate(trajectories):

                values = getattr(trajectory, f"{name.replace(' ', '_')}_error")
                if values is None:
                    raise ValueError(f"Trajectory {n} has no {name} error, run calculate_sim_error on it first")

                times, values = np.array(trajectory.times), np.array(values)
                line, = ax.plot(
                    times, values, linestyle=LINE_STYLES[n % len(LINE_STYLES)], linewidth=1.5,
                    color=STYLE["text.color"], alpha=1 if n == 0 else 0.7
                )
                curves.append((line, times, values))

            self._format_time_axis(ax, f"Relative {name} error")

        axes[-1].set_xlabel("Time")

        return curves

    def _draw_differences(self, axes, aligned):

        curves = []

        for ax, name, title in zip(axes, ["positions", "velocities"], ["|Δ position|", "|Δ velocity|"]):
            for n, trajectory in enumerate(aligned[1:], start=1):

                # Distance to the same body in the reference, (time, body)
                distance = np.linalg.norm(getattr(trajectory, name) - getattr(aligned[0], name), axis=2)

                for i, values in enumerate(distance.T):
                    line, = ax.plot(
                        trajectory.times, values, color=BODY_COLORS[i % len(BODY_COLORS)],
                        linestyle=LINE_STYLES[n % len(LINE_STYLES)], linewidth=1.5
                    )
                    curves.append((line, trajectory.times, values))

            self._format_time_axis(ax, f"{title} to reference")
            ax.set_xlabel("Time")

        return curves

    def _draw_legend(self, fig, trajectories, show_trajectory, show_difference):

        # Outside the axes, the animated background would be drawn over it
        handles = []

        if show_trajectory or show_difference:
            bodies = max((t.bodies for t in trajectories), key=len)
            handles += [
                Line2D([], [], color=BODY_COLORS[i % len(BODY_COLORS)], marker="o",
                       label=f"Body {i}:  m = {b.mass:.3g},  r = {b.radius:.3g}")
                for i, b in enumerate(bodies)
            ]
        if len(trajectories) > 1:
            for n, t in enumerate(trajectories):
                label = t.integrator or f"trajectory {n}"
                label += f", dt = {t.dt:g}" if t.dt is not None else ""
                handles.append(Line2D(
                    [], [], color=STYLE["text.color"], linestyle=LINE_STYLES[n % len(LINE_STYLES)],
                    label=label + (" (reference)" if n == 0 else "")
                ))

        if handles:
            fig.legend(
                handles=handles, loc="outside right upper", frameon=False, alignment="left", handlelength=3,
                title="dot size = mass (log)\nshaded disc = true radius" if show_trajectory else None
            )

    def _draw_trajectory(self, fig, ax, trajectories, center_of_mass, trail_length):

        # Draws the field, bodies, velocities and paths. trail_length = None draws the full paths and the
        # final state. Returns draw_state(frame), which moves everything to one snapshot

        reference = trajectories[0]

        # Square view around all trajectories
        low = np.min([t.positions.min(axis=(0, 1)) for t in trajectories], axis=0)
        high = np.max([t.positions.max(axis=(0, 1)) for t in trajectories], axis=0)
        center = (low + high) / 2
        half = 0.7 * max(high - low) + max(b.radius for t in trajectories for b in t.bodies) + 1e-6
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_aspect("equal")
        ax.set_xlabel("X position" + (" from center of mass" if center_of_mass else ""))
        ax.set_ylabel("Y position" + (" from center of mass" if center_of_mass else ""))
        ax.set_title(
            f"N-body simulation ({reference.integrator})" if len(trajectories) == 1 else "N-body comparison",
            loc="left"
        )

        # Field strength as background, field direction as small grey arrows
        def grid(n):
            offsets = ((np.arange(n) + 0.5) / n * 2 - 1) * half
            return np.meshgrid(center[0] + offsets, center[1] + offsets)

        fine, coarse = grid(150), grid(18)

        # Fixed color range over the whole run, so the animation does not flicker
        samples = np.linspace(0, len(reference.times) - 1, 20, dtype=int)
        strength = np.array([
            np.hypot(*self._gravity_field(reference, reference.positions[t], *fine)) for t in samples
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

        # Velocity arrows: the fastest speed of all runs spans 12.5% of the view
        top_speed = max(np.linalg.norm(t.velocities, axis=2).max() for t in trajectories) or 1.0
        top_mass = max(b.mass for t in trajectories for b in t.bodies) or 1

        # The other trajectories are drawn fainter than the reference
        draw_bodies = [
            self._draw_bodies(ax, t, n, top_mass, top_speed / (0.25 * half), trail_length)
            for n, t in enumerate(trajectories)
        ]
        ax.quiverkey(
            draw_bodies[0](0)[0], 0.85, 1.025, top_speed, f"velocity {top_speed:.2g}",
            labelpos="E", color=STYLE["text.color"]
        )

        time_text = ax.text(0.02, 0.96, "", transform=ax.transAxes, zorder=7, bbox={"facecolor": "#191919", "edgecolor": "none"})

        def draw_state(frame):

            positions = reference.positions[frame]
            image.set_data(np.maximum(np.hypot(*self._gravity_field(reference, positions, *fine)), vmin))

            gx, gy = self._gravity_field(reference, positions, *coarse)
            g = np.maximum(np.hypot(gx, gy), 1e-30)
            field_arrows.set_UVC(gx / g, gy / g)

            time_text.set_text(f"t = {reference.times[frame]:.2f}")

            return [image, field_arrows, *(a for draw in draw_bodies for a in draw(frame)), time_text]

        if trail_length is None:
            draw_state(len(reference.times) - 1)
            ax.set_title("hollow marker = start", loc="center", fontsize=9)

        return draw_state

    def _draw_bodies(self, ax, trajectory, n, top_mass, arrow_scale, trail_length):

        # Bodies of trajectory number n. Returns draw(frame), which gives the moved artists, velocity arrows first

        positions, velocities, bodies = trajectory.positions, trajectory.velocities, trajectory.bodies
        colors = [BODY_COLORS[i % len(BODY_COLORS)] for i in range(len(bodies))]
        linestyle = LINE_STYLES[n % len(LINE_STYLES)]
        alpha = 1 if n == 0 else 0.5

        # Disc = true radius, dot = mass (area on a log scale, so small bodies stay visible)
        relative = np.log10(np.maximum(np.array([b.mass for b in bodies]) / top_mass, 1e-4)) / 4 + 1
        dots = ax.scatter(
            *positions[0].T, s=70 + 130 * relative, c=colors, alpha=alpha,
            edgecolors=STYLE["axes.facecolor"], linewidths=1.5, zorder=5
        )
        discs = [
            ax.add_patch(Circle(p, b.radius, facecolor=c, edgecolor=c, alpha=0.35 * alpha, zorder=3))
            for p, b, c in zip(positions[0], bodies, colors)
        ]
        arrows = ax.quiver(
            *positions[0].T, *velocities[0].T, color=colors, alpha=alpha, angles="xy",
            scale_units="xy", scale=arrow_scale, width=0.005, zorder=6
        )
        # Only the reference gets numbers, they would overlap
        names = [
            ax.annotate(
                str(i), p, xytext=(9, 9), textcoords="offset points",
                fontweight="bold", clip_on=True, zorder=7
            )
            for i, p in enumerate(positions[0])
        ] if n == 0 else []

        trails = []
        if trail_length is None:
            for i, color in enumerate(colors):
                ax.plot(*positions[:, i].T, color=color, linestyle=linestyle, linewidth=1.5, alpha=0.8, zorder=2)
                # Hollow marker = initial position
                ax.scatter(*positions[0, i], s=50, facecolors="none", edgecolors=color, linewidths=1.5, zorder=4)
        elif n == 0:
            trails = [ax.add_collection(LineCollection([], linewidths=2, zorder=2), autolim=False) for _ in colors]
        else:
            # No fading here: a line of separate segments cannot be dashed
            trails = [ax.plot([], [], color=c, linestyle=linestyle, linewidth=1.5, alpha=0.8, zorder=2)[0] for c in colors]

        def draw(frame):

            dots.set_offsets(positions[frame])
            arrows.set_offsets(positions[frame])
            arrows.set_UVC(*velocities[frame].T)
            for disc, position in zip(discs, positions[frame]):
                disc.center = position
            for name, position in zip(names, positions[frame]):
                name.xy = position

            recent = positions[max(0, frame - (trail_length or 0)):frame + 1]
            for i, (trail, color) in enumerate(zip(trails, colors)):
                if n == 0:
                    # One segment per step, so the tail can fade out
                    trail.set_segments(np.stack([recent[:-1, i], recent[1:, i]], axis=1))
                    trail.set_color([to_rgba(color, a) for a in np.linspace(0, 1, len(recent) - 1)])
                else:
                    trail.set_data(*recent[:, i].T)

            return [arrows, *trails, *discs, dots, *names]

        return draw
