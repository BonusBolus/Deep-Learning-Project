"""Play back a system from a generated .pkl file in real time.

One simulation time unit lasts one second on screen (change with --speed).

    uv run python scr/showdata.py                    newest file in data/trajectory_local/, system 0
    uv run python scr/showdata.py --system 5         another system
    uv run python scr/showdata.py --list              what is in the file
    uv run python scr/showdata.py --view errors       only errors (or: trajectory)
    uv run python scr/showdata.py --speed 0.5        half speed
    uv run python scr/showdata.py path/to/file.pkl   a specific file
"""
import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation

import NBodyPlotter as plotter_module

FPS = 50


def resample(trajectory, speed):
    """Copy of the trajectory with evenly spaced time steps (the simulator's steps are uneven)."""
    t, keep = np.unique(trajectory.times, return_index=True)  # also removes duplicate times
    clean = replace(
        trajectory, times=t,
        positions=np.array(trajectory.positions)[keep],
        velocities=np.array(trajectory.velocities)[keep],
    )
    new_t = np.linspace(t[0], t[-1], int(np.ceil((t[-1] - t[0]) / speed * FPS)) + 1)

    # reuse the plotter's interpolation: the first trajectory only supplies the time steps
    empty = np.zeros((len(new_t), len(trajectory.bodies), 2))
    grid = replace(clean, times=new_t, positions=empty, velocities=empty)
    result = plotter_module.NBodyPlotter()._on_reference_times([grid, clean])[1]

    for name in ("energy_error", "momentum_error", "angular_momentum_error"):
        values = getattr(trajectory, name)
        if values is not None:
            setattr(result, name, np.interp(new_t, t, np.array(values)[keep]))
    return result


def play_in_real_time(times, speed):
    """Make the plotter pick each frame from the clock, so slow drawing skips frames instead of lagging."""
    def animation(fig, update, frames, **kwargs):
        def clock_frames():
            start = time.perf_counter()
            frame = 0
            while frame < frames - 1:
                simulated = times[0] + (time.perf_counter() - start) * speed
                frame = min(int(np.searchsorted(times, simulated, side="right")) - 1, frames - 1)
                yield frame

        return FuncAnimation(fig, update, frames=clock_frames, cache_frame_data=False, **kwargs)

    plotter_module.FuncAnimation = animation


def main():
    parser = argparse.ArgumentParser(description="Show generated N-body data in real time")
    parser.add_argument("file", nargs="?", type=Path, help=".pkl file (default: newest in data/trajectory_local/)")
    parser.add_argument("--system", type=int, default=0)
    parser.add_argument("--run", type=int, default=0)
    parser.add_argument("--speed", type=float, default=1.0, help="simulation time units per second")
    parser.add_argument("--view", choices=["both", "trajectory", "errors"], default="both")
    parser.add_argument("--list", action="store_true", help="list the systems in the file and stop")
    args = parser.parse_args()

    if args.speed <= 0:
        parser.error("--speed must be larger than 0")

    path = args.file
    if path is None:
        files = list((Path(__file__).parent.parent / "data" / "trajectory_local").glob("*.pkl"))
        if not files:
            parser.error("no .pkl files in data/trajectory_local/, run generateTrajectories.py first")
        path = max(files, key=lambda f: f.stat().st_mtime)

    data = pd.read_pickle(path)
    if args.list:
        print(path.name)
        for _, row in data.iterrows():
            t = row["trajectory"]
            masses = ", ".join(f"{b.mass:.2f}" for b in t.bodies)
            print(f"system {row['system']:>3}  run {row['run']}  time {t.sim_time:5.2f}  masses {masses}")
        return

    rows = data[(data["system"] == args.system) & (data["run"] == args.run)]
    if rows.empty:
        parser.error(f"system {args.system}, run {args.run} not found (systems 0 to {data['system'].max()})")

    trajectory = resample(rows["trajectory"].iloc[0], args.speed)
    duration = (trajectory.times[-1] - trajectory.times[0]) / args.speed
    print(f"{path.name}: system {args.system}, {len(trajectory.bodies)} bodies, {duration:.1f} s playback")

    play_in_real_time(trajectory.times, args.speed)
    plotter = plotter_module.NBodyPlotter()
    if args.view == "trajectory":
        plotter.animate_trajectory(trajectory, interval=1000 // FPS, trail_length=FPS)
    elif args.view == "errors":
        plotter.animate_errors(trajectory, interval=1000 // FPS)
    else:
        plotter.animate_trajectory_and_errors(trajectory, interval=1000 // FPS, trail_length=FPS)


if __name__ == "__main__":
    main()