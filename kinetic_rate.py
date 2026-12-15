#!/usr/bin/env python3
"""Estimate kinetic rates for the least-action basin transitions.

The simulated trajectory points are assigned to their nearest global basin
only when the probability-landscape height ``U = -log p`` is below the
configured basin level; other points remain unassigned. The basin boundary is
therefore the corresponding 3D isosurface ``U = basin_level``.
For a directed transition A -> B:

* ``N_AB`` is the number of observed direct A -> B jumps between consecutive
  saved points. Repeated jumps by one trajectory are counted separately.
* ``T_A`` is the total residence time in A across the whole ensemble,
  including repeated returns to A and final censored intervals.
* ``k_AB = N_AB / T_A``.

The same calculation is reported for both directions of every adjacent basin
pair on the five least-action paths.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SIM_DIR = PROJECT_ROOT / "sim"
DEFAULT_TRAJECTORIES = DEFAULT_SIM_DIR / "trajectories_1M_ot.npz"
DEFAULT_LANDSCAPE = DEFAULT_SIM_DIR / "potential_along_least_action_paths.npz"
DEFAULT_LANDSCAPE_GRID = DEFAULT_SIM_DIR / "U_grid_3d_ot.npz"
DEFAULT_BASINS = DEFAULT_SIM_DIR / "least_action_paths_ot_global.npz"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", type=Path, default=DEFAULT_TRAJECTORIES)
    parser.add_argument("--landscape", type=Path, default=DEFAULT_LANDSCAPE)
    parser.add_argument("--landscape-grid", type=Path, default=DEFAULT_LANDSCAPE_GRID)
    parser.add_argument("--basins", type=Path, default=DEFAULT_BASINS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_SIM_DIR)
    parser.add_argument(
        "--time-horizon",
        type=float,
        default=48.0,
        help="Time represented by the saved trajectory (default: 48.0 hours).",
    )
    parser.add_argument(
        "--time-step",
        type=float,
        default=None,
        help="Optional explicit sample spacing; otherwise time_horizon/(n_steps-1).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=10_000,
        help="Number of trajectories assigned per chunk (default: 10000).",
    )
    parser.add_argument(
        "--basin-level",
        type=float,
        default=12.0,
        help="Maximum U=-log(p) value for basin membership (default: 12.0).",
    )
    return parser.parse_args()


def text(value: object) -> str:
    return str(value.item() if isinstance(value, np.generic) else value)


def assign_basins_by_landscape_level(
    trajectories: np.ndarray,
    basin_coordinates: np.ndarray,
    xcent: np.ndarray,
    ycent: np.ndarray,
    zcent: np.ndarray,
    u_grid: np.ndarray,
    basin_level: float,
    chunk_size: int = 10_000,
) -> np.ndarray:
    """Assign points below a landscape level to their nearest basin.

    Points outside the landscape grid or with ``U > basin_level`` receive
    label ``-1``.
    """
    if trajectories.ndim != 3 or trajectories.shape[2] != 3:
        raise ValueError("trajectories must have shape (n_steps, n_trajectories, 3)")
    if basin_coordinates.ndim != 2 or basin_coordinates.shape[1] != 3:
        raise ValueError("basin_coordinates must have shape (n_basins, 3)")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if basin_level <= 0:
        raise ValueError("basin_level must be positive")
    if u_grid.shape != (len(xcent), len(ycent), len(zcent)):
        raise ValueError("u_grid shape must match the three landscape axes")
    n_steps, n_trajectories, _ = trajectories.shape
    labels = np.empty((n_steps, n_trajectories), dtype=np.int16)
    for start in range(0, n_trajectories, chunk_size):
        stop = min(start + chunk_size, n_trajectories)
        points = np.asarray(trajectories[:, start:stop, :], dtype=np.float32)
        # ||x-b||^2 = ||x||^2 + ||b||^2 - 2 x.b. This creates only the
        # current chunk's (time, trajectory, basin) distance matrix.
        point_norm = np.sum(points * points, axis=-1, keepdims=True)
        basin_norm = np.sum(basin_coordinates * basin_coordinates, axis=1)
        squared_distance = (
            point_norm
            + basin_norm[None, None, :]
            - 2.0 * np.einsum("tjc,bc->tjb", points, basin_coordinates)
        )
        nearest = np.argmin(squared_distance, axis=2)

        axes = (xcent, ycent, zcent)
        lower_indices = []
        axis_fractions = []
        inside_grid = np.ones(points.shape[:2], dtype=bool)
        for dimension, axis in enumerate(axes):
            values = points[..., dimension]
            inside_grid &= (values >= axis[0]) & (values <= axis[-1])
            lower = np.searchsorted(axis, values, side="right") - 1
            lower = np.clip(lower, 0, len(axis) - 2)
            fraction = (values - axis[lower]) / (axis[lower + 1] - axis[lower])
            lower_indices.append(lower)
            axis_fractions.append(fraction)

        ix, iy, iz = lower_indices
        fx, fy, fz = axis_fractions
        point_u = np.zeros(points.shape[:2], dtype=float)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    weight = (
                        (fx if dx else 1.0 - fx)
                        * (fy if dy else 1.0 - fy)
                        * (fz if dz else 1.0 - fz)
                    )
                    point_u += weight * u_grid[ix + dx, iy + dy, iz + dz]
        point_u[~inside_grid] = np.nan
        nearest[~np.isfinite(point_u) | (point_u > basin_level)] = -1
        labels[:, start:stop] = nearest
    return labels


def accumulate_chunk_statistics(
    basin_labels: np.ndarray,
    dt: float,
    n_basins: int,
    counters: dict[str, np.ndarray],
) -> None:
    """Accumulate direct jumps and residence times for one label chunk."""
    initial_labels = basin_labels[0]
    assigned_initial = initial_labels[initial_labels >= 0]
    counters["n_start"] += np.bincount(
        assigned_initial, minlength=n_basins
    ).astype(np.int64)

    # Every trajectory contributes to residence time, not only trajectories
    # that started in the source basin. Each adjacent A -> B pair is one
    # observed jump, so a later return to A can produce another jump.
    assigned_left_labels = basin_labels[:-1].ravel()
    assigned_left_labels = assigned_left_labels[assigned_left_labels >= 0]
    counters["t_a_intervals"] += np.bincount(
        assigned_left_labels, minlength=n_basins
    ).astype(np.int64)
    counters["residence_trajectory_count"] += np.array(
        [np.sum(np.any(basin_labels[:-1] == basin, axis=0)) for basin in range(n_basins)],
        dtype=np.int64,
    )
    left_labels = basin_labels[:-1].ravel()
    right_labels = basin_labels[1:].ravel()
    assigned_pairs = (left_labels >= 0) & (right_labels >= 0)
    direct_jumps = (
        left_labels[assigned_pairs] * n_basins + right_labels[assigned_pairs]
    )
    counters["n_ab"] += np.bincount(
        direct_jumps, minlength=n_basins * n_basins
    ).reshape(n_basins, n_basins).astype(np.int64)
    counters["n_ab_events"] += np.bincount(
        direct_jumps, minlength=n_basins * n_basins
    ).reshape(n_basins, n_basins).astype(np.int64)


def transition_statistics(
    basin_labels: np.ndarray,
    basin_a: int,
    basin_b: int,
    dt: float,
) -> dict[str, float | int]:
    """Calculate direct-jump N_AB and ensemble residence time T_A."""
    n_start_a = int(np.sum(basin_labels[0] == basin_a))
    t_a_intervals = int(np.sum(basin_labels[:-1] == basin_a))
    n_ab_events = int(
        np.sum((basin_labels[:-1] == basin_a) & (basin_labels[1:] == basin_b))
    )
    n_with_residence_in_a = int(
        np.sum(np.any(basin_labels[:-1] == basin_a, axis=0))
    )
    t_a = float(t_a_intervals * dt)
    n_ab = n_ab_events
    rate = n_ab / t_a if t_a > 0.0 else np.nan

    return {
        "n_start_a": n_start_a,
        "n_ab": n_ab,
        "n_ab_events": n_ab_events,
        "n_with_residence_in_a": n_with_residence_in_a,
        "t_a": t_a,
        "rate": rate,
    }


def main() -> None:
    args = parse_args()
    if args.time_horizon <= 0:
        raise ValueError("--time-horizon must be positive.")
    if args.chunk_size < 1:
        raise ValueError("--chunk-size must be positive.")
    if args.basin_level <= 0:
        raise ValueError("--basin-level must be positive.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with np.load(args.trajectories, allow_pickle=False) as archive:
        if "trajectories" not in archive:
            raise KeyError(f"{args.trajectories} does not contain 'trajectories'.")
        # Preserve the on-disk dtype (the 1M simulation is stored as float16)
        # and promote only the active chunk inside the basin classifier.
        trajectories = np.asarray(archive["trajectories"])

    if trajectories.ndim != 3 or trajectories.shape[2] != 3:
        raise ValueError(
            f"Expected trajectories with shape (n_steps, n_trajectories, 3), got {trajectories.shape}."
        )
    n_steps, n_trajectories, _ = trajectories.shape
    if n_steps < 2:
        raise ValueError("At least two saved trajectory time points are required.")
    dt = (
        float(args.time_step)
        if args.time_step is not None
        else float(args.time_horizon) / float(n_steps - 1)
    )
    if dt <= 0:
        raise ValueError("The time step must be positive.")

    with np.load(args.basins, allow_pickle=False) as basin_archive:
        all_basins = np.asarray(basin_archive["all_basins"], dtype=float)
        if "valid_indices" in basin_archive:
            valid_indices = np.asarray(basin_archive["valid_indices"], dtype=int)
        elif all_basins.shape[1] >= 4:
            valid_indices = np.flatnonzero(all_basins[:, 3] < 20.0)
        else:
            valid_indices = np.arange(len(all_basins), dtype=int)

    basin_coordinates = all_basins[valid_indices, :3]
    n_basins = len(valid_indices)
    with np.load(args.landscape_grid, allow_pickle=False) as grid_archive:
        required_grid_arrays = {"U", "xcent", "ycent", "zcent"}
        missing_grid_arrays = required_grid_arrays.difference(grid_archive.files)
        if missing_grid_arrays:
            raise KeyError(
                f"{args.landscape_grid} is missing arrays: {sorted(missing_grid_arrays)}"
            )
        u_grid = np.asarray(grid_archive["U"], dtype=float)
        xcent = np.asarray(grid_archive["xcent"], dtype=float)
        ycent = np.asarray(grid_archive["ycent"], dtype=float)
        zcent = np.asarray(grid_archive["zcent"], dtype=float)
    print(
        f"Assigning {n_steps * n_trajectories:,} simulated points to "
        f"{n_basins} basins below U={args.basin_level:g} in chunks of "
        f"{args.chunk_size:,}..."
    )

    counters = {
        "n_start": np.zeros(n_basins, dtype=np.int64),
        "n_ab": np.zeros((n_basins, n_basins), dtype=np.int64),
        "n_ab_events": np.zeros((n_basins, n_basins), dtype=np.int64),
        "t_a_intervals": np.zeros(n_basins, dtype=np.int64),
        "residence_trajectory_count": np.zeros(n_basins, dtype=np.int64),
    }
    for start in range(0, n_trajectories, args.chunk_size):
        stop = min(start + args.chunk_size, n_trajectories)
        local_labels = assign_basins_by_landscape_level(
            trajectories[:, start:stop, :],
            basin_coordinates,
            xcent,
            ycent,
            zcent,
            u_grid,
            args.basin_level,
            chunk_size=args.chunk_size,
        )
        accumulate_chunk_statistics(local_labels, dt, n_basins, counters)

    with np.load(args.landscape, allow_pickle=False) as landscape_archive:
        path_labels = np.asarray([text(v) for v in landscape_archive["path_labels"]])
        path_sequences = np.asarray(landscape_archive["path_sequences"], dtype=int)

    rows = []
    for path_index, path_label in enumerate(path_labels):
        sequence = path_sequences[path_index]
        for segment_index, (basin_a, basin_b) in enumerate(zip(sequence[:-1], sequence[1:])):
            for direction, source, target in (
                ("forward", int(basin_a), int(basin_b)),
                ("backward", int(basin_b), int(basin_a)),
            ):
                source_local = int(np.flatnonzero(valid_indices == source)[0])
                target_local = int(np.flatnonzero(valid_indices == target)[0])
                t_a = float(counters["t_a_intervals"][source_local] * dt)
                n_ab = int(counters["n_ab"][source_local, target_local])
                statistics = {
                    "n_start_a": int(counters["n_start"][source_local]),
                    "n_ab": n_ab,
                    "n_ab_events": int(
                        counters["n_ab_events"][source_local, target_local]
                    ),
                    "n_with_residence_in_a": int(
                        counters["residence_trajectory_count"][source_local]
                    ),
                    "t_a": t_a,
                    "rate": n_ab / t_a if t_a > 0 else np.nan,
                }
                rows.append(
                    {
                        "path_index": path_index + 1,
                        "path_label": path_label,
                        "segment_index": segment_index + 1,
                        "direction": direction,
                        "from_basin": f"G{source + 1}",
                        "to_basin": f"G{target + 1}",
                        "n_start_from": statistics["n_start_a"],
                        "N_AB": statistics["n_ab"],
                        "N_AB_events": statistics["n_ab_events"],
                        "n_with_residence_in_A": statistics["n_with_residence_in_a"],
                        "N_AB_definition": "direct_A_to_B_jumps_between_consecutive_saved_points",
                        "T_A": statistics["t_a"],
                        "kinetic_rate": statistics["rate"],
                        "dt": dt,
                        "basin_level": args.basin_level,
                        "time_horizon": args.time_horizon,
                        "n_trajectories": n_trajectories,
                    }
                )

    output_csv = args.output_dir / "kinetic_rates_least_action_paths.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    output_npz = args.output_dir / "kinetic_rates_least_action_paths.npz"
    np.savez_compressed(
        output_npz,
        path_labels=path_labels,
        path_sequences=path_sequences,
        dt=np.float64(dt),
        time_horizon=np.float64(args.time_horizon),
        basin_level=np.float64(args.basin_level),
        n_ab=np.asarray([row["N_AB"] for row in rows], dtype=int),
        t_a=np.asarray([row["T_A"] for row in rows], dtype=float),
        kinetic_rate=np.asarray([row["kinetic_rate"] for row in rows], dtype=float),
    )

    print(f"Saved kinetic-rate table: {output_csv}")
    print(f"Saved kinetic-rate arrays: {output_npz}")
    for row in rows:
        rate = row["kinetic_rate"]
        rate_text = f"{rate:.6g}" if np.isfinite(rate) else "nan"
        print(
            f"{row['path_label']} | {row['from_basin']}→{row['to_basin']} | "
            f"N_AB={row['N_AB']} | T_A={row['T_A']:.6g} | k={rate_text}"
        )


if __name__ == "__main__":
    main()
