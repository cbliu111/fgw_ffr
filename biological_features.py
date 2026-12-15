#!/usr/bin/env python3
"""
Assign cells to selected global minima and summarize their abundance over time.

The basin coordinates are defined in the same standardized 3-D embedding used
to construct the potential landscape. Cells are assigned exclusively to the
nearest basin. By default, every basin in ``valid_indices`` from
``basins_least_action_paths_global.py`` is used, meaning every basin with
``U < 20`` in the saved ``all_basins`` array. Use ``--basin-indices`` when a
specific subset is required.

Outputs (under ``--output-dir``):
  - cell_basin_assignments.csv: one assigned basin and distance per cell
  - basin_abundance.csv: counts and fractions for every time/basin pair
  - selected_global_basins.csv: coordinates and potential values used
  - selected_emt_cell_features.csv: top-k basin-discriminating cell features
  - basin_average_emt_feature_matrix.csv: raw basin mean matrix for those features
  - basin_average_emt_feature_matrix_zscore.csv: standardized version for comparison
  - basin_average_emt_feature_bars.png: basin differences for those features
  - sampled_aligned_cell_contours.npz: up to 200 aligned contours per basin
  - sampled_cell_contours.png: stacked contour-distribution panels
  - global_basin_G*_abundance.png: one bar plot per basin
  - global_basin_abundance_*panels.png: combined panel figure
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "data" / "cell_data_FGW.h5ad"
DEFAULT_EMBEDDING = PROJECT_ROOT / "data" / "umap_3d_embedding.npy"
DEFAULT_BASINS = PROJECT_ROOT / "sim" / "least_action_paths_ot_global.npz"
DEFAULT_OUTPUT = PROJECT_ROOT / "sim" / "biological_features"
DEFAULT_FEATURE_CSV = PROJECT_ROOT / "data" / "Cells.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--embedding", type=Path, default=DEFAULT_EMBEDDING)
    parser.add_argument("--basins", type=Path, default=DEFAULT_BASINS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--n-basins",
        type=int,
        default=None,
        help="Optional cap on the number of valid basins, preserving basin order.",
    )
    parser.add_argument(
        "--basin-indices",
        type=str,
        default=None,
        help="Comma-separated one-based basin IDs, for example 1,2,3,5,7.",
    )
    parser.add_argument(
        "--u-max",
        type=float,
        default=20.0,
        help="Only basins with U < this value are valid (default: 20).",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--top-k",
        type=int,
        default=1000,
        help="Number of cell features that most distinguish basin-average profiles.",
    )
    parser.add_argument(
        "--feature-names",
        type=Path,
        default=DEFAULT_FEATURE_CSV,
        help=(
            "CellProfiler Cells.csv whose second row supplies the cell_feature "
            "names (default: data/labels/12_0h_1/Cells.csv)."
        ),
    )
    parser.add_argument(
        "--contour-points",
        type=int,
        default=128,
        help="Number of points used for each averaged closed contour.",
    )
    parser.add_argument(
        "--contour-samples",
        type=int,
        default=1000,
        help="Maximum number of aligned contours sampled per basin.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed used when sampling contours.",
    )
    return parser.parse_args()


def load_selected_basins(
    path: Path,
    n_basins: int | None,
    u_max: float,
    basin_indices: str | None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return coordinates, potential values, and labels for selected basins."""
    with np.load(path, allow_pickle=False) as archive:
        if "all_basins" not in archive:
            raise KeyError(f"{path} does not contain an 'all_basins' array")
        all_basins = np.asarray(archive["all_basins"], dtype=float)

    if all_basins.ndim != 2 or all_basins.shape[1] < 3:
        raise ValueError("all_basins must have shape (n_basins, >=3)")

    if all_basins.shape[1] >= 4:
        potential = all_basins[:, 3]
        # Match valid_indices in basins_least_action_paths_global.py exactly:
        # valid basins satisfy U < 20 (or the user-supplied threshold).
        valid = np.isfinite(potential) & (potential < u_max)
    else:
        potential = np.full(all_basins.shape[0], np.nan)
        valid = np.ones(all_basins.shape[0], dtype=bool)

    if basin_indices is not None:
        try:
            selected = np.array(
                [int(value.strip()) - 1 for value in basin_indices.split(",")],
                dtype=int,
            )
        except ValueError as exc:
            raise ValueError("--basin-indices must be comma-separated integers") from exc
        if selected.size == 0:
            raise ValueError("--basin-indices cannot be empty")
        if np.any(selected < 0) or np.any(selected >= len(all_basins)):
            raise IndexError("A basin index is outside the all_basins array")
        if np.any(~valid[selected]):
            raise ValueError("--basin-indices contains a basin outside valid_indices")
    else:
        valid_indices = np.flatnonzero(valid)
        if valid_indices.size == 0:
            raise ValueError("No valid basins found with the requested U threshold")
        if n_basins is not None and valid_indices.size < n_basins:
            raise ValueError(
                f"Only {valid_indices.size} valid basins are available, "
                f"but {n_basins} were requested"
            )
        selected = valid_indices if n_basins is None else valid_indices[:n_basins]

    labels = [f"G{i + 1}" for i in selected]
    return all_basins[selected, :3], potential[selected], labels


def numeric_time_values(adata: Any) -> tuple[np.ndarray, list[object]]:
    """Convert time observations to sortable values while preserving labels."""
    import pandas as pd

    if "time" not in adata.obs:
        raise KeyError("AnnData.obs must contain a 'time' column")

    raw = adata.obs["time"]
    numeric = pd.to_numeric(raw.astype(str), errors="coerce").to_numpy()
    if np.all(np.isfinite(numeric)):
        levels = sorted(np.unique(numeric).tolist())
        return numeric, levels

    labels = raw.astype(str).to_numpy()
    levels = sorted(np.unique(labels).tolist())
    level_to_int = {value: i for i, value in enumerate(levels)}
    sortable = np.array([level_to_int[value] for value in labels], dtype=float)
    return sortable, levels


def assign_cells(
    embedding: np.ndarray,
    basin_coords: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign every cell to its nearest selected basin in embedding space."""
    if embedding.ndim != 2 or embedding.shape[1] != 3:
        raise ValueError("The embedding must have shape (n_cells, 3)")
    if embedding.shape[0] == 0:
        raise ValueError("The embedding contains no cells")

    delta = embedding[:, None, :] - basin_coords[None, :, :]
    distances = np.sqrt(np.sum(delta * delta, axis=2))
    assigned = np.argmin(distances, axis=1)
    assigned_distance = distances[np.arange(len(embedding)), assigned]
    return assigned, assigned_distance


def make_abundance_table(
    time_sortable: np.ndarray,
    time_levels: list[object],
    assigned: np.ndarray,
    basin_labels: list[str],
) -> pd.DataFrame:
    """Create a long table with counts and within-time-point fractions."""
    import pandas as pd

    time_key = pd.Series(time_sortable).rank(method="dense").astype(int).to_numpy()
    basin_key = np.asarray([basin_labels[i] for i in assigned], dtype=object)

    counts = pd.crosstab(time_key, basin_key)
    counts = counts.reindex(
        index=range(1, len(time_levels) + 1), columns=basin_labels, fill_value=0
    )
    counts.index = time_levels
    counts.index.name = "time"
    counts = counts.astype(int)

    fractions = counts.div(counts.sum(axis=1), axis=0).fillna(0.0)

    rows = []
    for time_value in time_levels:
        for basin in basin_labels:
            rows.append(
                {
                    "time": time_value,
                    "basin": basin,
                    "count": int(counts.loc[time_value, basin]),
                    "abundance": float(fractions.loc[time_value, basin]),
                }
            )
    return pd.DataFrame(rows)


def feature_names(
    adata: Any, n_features: int, names_path: Path | None = None
) -> list[str]:
    """Return explicit cell-feature names from a file or AnnData metadata."""
    if names_path is not None:
        values = cellprofiler_cell_feature_names(names_path, n_features)
        if len(values) != n_features:
            raise ValueError(
                f"{names_path} contains {len(values)} names, expected {n_features}"
            )
        return values

    for key in ("cell_feature_names", "cell_features", "feature_names"):
        names = adata.uns.get(key)
        if names is not None and len(names) == n_features:
            return [str(name) for name in names]
    return [f"cell_feature_{i}" for i in range(n_features)]


def cellprofiler_cell_feature_names(path: Path, n_features: int) -> list[str]:
    """Recover the 621 common CellProfiler feature names used in ``cell_feature``.

    The first two CSV rows are object names and feature names. The notebook
    that created the AnnData object selected the common Cells/Nuclei features
    between Correlation_Correlation_DNA_ER and Texture_Variance_Mito_5_03_256.
    """
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        try:
            objects = next(reader)
            names = next(reader)
        except StopIteration as exc:
            raise ValueError(f"{path} must contain two header rows") from exc

    if len(objects) != len(names):
        raise ValueError(f"Header rows in {path} have different lengths")
    cells = [name for obj, name in zip(objects, names) if obj == "Cells"]
    nuclei = {name for obj, name in zip(objects, names) if obj == "Nuclei"}
    start_name = "Correlation_Correlation_DNA_ER"
    end_name = "Texture_Variance_Mito_5_03_256"
    try:
        start = cells.index(start_name)
        end = cells.index(end_name)
    except ValueError as exc:
        raise ValueError(
            f"Could not find the expected CellProfiler feature range in {path}"
        ) from exc
    common = [name for name in cells[start : end + 1] if name in nuclei]
    if len(common) != n_features:
        raise ValueError(
            f"CellProfiler header gives {len(common)} common features, "
            f"but cell_feature has {n_features} columns"
        )
    return common


def summarize_cell_features(
    adata: Any,
    assigned: np.ndarray,
    basin_labels: list[str],
    top_k: int,
    names_path: Path | None = None,
) -> tuple[Any, Any, Any, Any]:
    """Select features separating basin means and return their mean matrices."""
    import pandas as pd

    if "cell_feature" not in adata.obsm:
        raise KeyError("AnnData.obsm must contain 'cell_feature'")

    features = np.asarray(adata.obsm["cell_feature"], dtype=float)
    if features.ndim != 2 or features.shape[0] != len(assigned):
        raise ValueError("obsm['cell_feature'] must have shape (n_cells, n_features)")
    if top_k < 1:
        raise ValueError("--top-k must be positive")

    names = feature_names(adata, features.shape[1], names_path)
    top_k = min(top_k, features.shape[1])
    mean_rows = []

    for basin_index, basin in enumerate(basin_labels):
        values = features[assigned == basin_index]
        means = np.nanmean(values, axis=0)
        mean_rows.append(pd.Series(means, index=names, name=basin))

    basin_means = pd.DataFrame(mean_rows)
    # Rank by variance of basin-average z-scores, not within-basin variance.
    # This selects features that distinguish the global minima from one another.
    global_mean = np.nanmean(features, axis=0)
    global_std = np.nanstd(features, axis=0)
    global_std[~np.isfinite(global_std) | (global_std <= 1e-12)] = 1.0
    basin_z = (basin_means.to_numpy(dtype=float) - global_mean) / global_std
    between_variance = np.var(basin_z, axis=0, ddof=1) if len(basin_labels) > 1 else np.zeros(features.shape[1])
    between_range = np.ptp(basin_z, axis=0)
    score = np.nan_to_num(between_variance, nan=-np.inf)
    selected_indices = np.argsort(score)[::-1][:top_k]
    selected_names = [names[index] for index in selected_indices]

    selected_z = pd.DataFrame(
        basin_z[:, selected_indices], index=basin_labels, columns=selected_names
    )
    selected_raw = basin_means.loc[:, selected_names].copy()
    selected_table = pd.DataFrame(
        {
            "rank": np.arange(1, len(selected_indices) + 1),
            "feature_index": selected_indices,
            "feature": selected_names,
            "between_basin_variance_z": between_variance[selected_indices],
            "between_basin_range_z": between_range[selected_indices],
        }
    )
    selected_table["selected_feature_name"] = selected_table["feature"]
    return basin_means, selected_raw, selected_z, selected_table


def resample_closed_contour(contour: np.ndarray, n_points: int) -> np.ndarray:
    """Resample a 2-D closed contour uniformly along arc length."""
    contour = np.asarray(contour, dtype=float)
    if contour.ndim != 2 or contour.shape[1] != 2:
        raise ValueError("Each cell_contour entry must have shape (n_points, 2)")
    contour = contour[np.all(np.isfinite(contour), axis=1)]
    if contour.shape[0] < 3:
        raise ValueError("A contour needs at least three finite points")

    closed = np.vstack([contour, contour[0]])
    segment_length = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(segment_length)])
    keep = np.concatenate([[True], np.diff(arc) > 1e-12])
    closed = closed[keep]
    arc = arc[keep]
    if arc[-1] <= 0:
        raise ValueError("Contour has zero perimeter")

    target = np.linspace(0.0, arc[-1], n_points, endpoint=False)
    x = np.interp(target, arc, closed[:, 0])
    y = np.interp(target, arc, closed[:, 1])
    return np.column_stack([x, y])


def center_and_align_contour(contour: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Center and Procrustes-align a contour without changing its scale."""
    centered = contour - contour.mean(axis=0, keepdims=True)
    extent = np.sqrt(np.mean(np.sum(centered * centered, axis=1)))
    if not np.isfinite(extent) or extent <= 1e-12:
        raise ValueError("Contour has zero spatial extent")

    best_error = np.inf
    best = centered
    for shift in range(centered.shape[0]):
        candidate = np.roll(centered, shift, axis=0)
        left, _, right = np.linalg.svd(candidate.T @ reference)
        rotation = left @ right
        if np.linalg.det(rotation) < 0:
            left[:, -1] *= -1
            rotation = left @ right
        candidate = candidate @ rotation
        error = np.mean((candidate - reference) ** 2)
        if error < best_error:
            best_error = error
            best = candidate
    return best


def sample_aligned_contours(
    adata: Any,
    assigned: np.ndarray,
    basin_labels: list[str],
    n_points: int,
    n_samples: int = 200,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Sample aligned, centered contours while preserving each cell's scale."""
    if "cell_contour" not in adata.obsm:
        raise KeyError("AnnData.obsm must contain 'cell_contour'")
    if n_points < 3:
        raise ValueError("--contour-points must be at least 3")
    if n_samples < 1:
        raise ValueError("--contour-samples must be positive")

    contours = adata.obsm["cell_contour"]
    rng = np.random.default_rng(seed)
    sampled: dict[str, np.ndarray] = {}
    for basin_index, basin in enumerate(basin_labels):
        indices = np.flatnonzero(assigned == basin_index)
        resampled = []
        for cell_index in indices:
            try:
                resampled.append(resample_closed_contour(contours[cell_index], n_points))
            except ValueError:
                continue
        if not resampled:
            raise ValueError(f"No usable cell contours were found for {basin}")

        reference = resampled[0] - resampled[0].mean(axis=0, keepdims=True)
        # Iterate once after the initial alignment to reduce reference-cell bias.
        aligned = [center_and_align_contour(contour, reference) for contour in resampled]
        reference = np.mean(aligned, axis=0)
        aligned = [center_and_align_contour(contour, reference) for contour in resampled]
        if len(aligned) > n_samples:
            selected = rng.choice(len(aligned), size=n_samples, replace=False)
            aligned = [aligned[index] for index in selected]
        sampled[basin] = np.stack(aligned, axis=0)
    return sampled


def plot_sampled_contours(
    sampled_contours: dict[str, np.ndarray], output_dir: Path, dpi: int
) -> None:
    """Plot sampled aligned contours in one stacked panel per basin."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_basins = len(sampled_contours)
    fig, axes = plt.subplots(
        nrows=n_basins,
        ncols=1,
        figsize=(7.0, max(3.0, 3.2 * n_basins)),
        squeeze=False,
    )
    colors = plt.get_cmap("tab10").colors
    for index, (basin, contours) in enumerate(sampled_contours.items()):
        ax = axes[index, 0]
        color = colors[index % 10]
        for contour in contours:
            closed = np.vstack([contour, contour[0]])
            ax.plot(closed[:, 0], closed[:, 1], lw=0.45, alpha=0.10, color=color)
        ax.axhline(0, color="0.85", lw=0.6, zorder=0)
        ax.axvline(0, color="0.85", lw=0.6, zorder=0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"{basin}: {len(contours)} sampled aligned contours", loc="left")
        ax.set_xlabel("Centered contour x coordinate")
        ax.set_ylabel("Centered contour y coordinate")
    fig.suptitle("Cell-contour distributions by global basin (scale preserved)", y=0.998)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    fig.savefig(output_dir / "sampled_cell_contours.png", dpi=dpi)
    plt.close(fig)


def plot_basin_feature_matrix(
    basin_feature_matrix: Any, output_dir: Path, dpi: int
) -> None:
    """Plot z-scored basin-average values for the selected EMT features."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = basin_feature_matrix.to_numpy(dtype=float)
    n_basins, n_features = values.shape
    positions = np.arange(n_features, dtype=float)
    width = 0.8 / max(n_basins, 1)
    fig, ax = plt.subplots(figsize=(max(8.0, 1.2 * n_features), 5.2))
    colors = plt.get_cmap("tab10").colors
    for index, basin in enumerate(basin_feature_matrix.index):
        offset = (index - (n_basins - 1) / 2.0) * width
        ax.bar(
            positions + offset,
            values[index],
            width=width,
            color=colors[index % 10],
            label=basin,
        )
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(positions)
    ax.set_xticklabels(basin_feature_matrix.columns, rotation=45, ha="right")
    ax.set_ylabel("Basin-average feature value (global z-score)")
    ax.set_title("EMT-relevant morphology features distinguishing global minima")
    ax.legend(title="Basin", frameon=False, ncol=min(4, n_basins))
    fig.tight_layout()
    fig.savefig(output_dir / "basin_average_emt_feature_bars.png", dpi=dpi)
    plt.close(fig)


def plot_basin_bars(
    abundance: pd.DataFrame,
    basin_labels: list[str],
    output_dir: Path,
    dpi: int,
) -> None:
    """Write one abundance bar plot per basin and a combined panel plot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    colors = ["#E63946", "#2A9D8F", "#E9C46A", "#264653", "#F4A261"]
    color_map = {label: colors[i % len(colors)] for i, label in enumerate(basin_labels)}

    for basin in basin_labels:
        frame = abundance[abundance["basin"] == basin]
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        ax.bar(
            frame["time"].astype(str),
            100.0 * frame["abundance"],
            color=color_map[basin],
            edgecolor="black",
            linewidth=0.5,
        )
        ax.set_title(f"{basin} abundance over time")
        ax.set_xlabel("Time")
        ax.set_ylabel("Abundance (%)")
        ax.set_ylim(0, max(1.0, float((100.0 * frame["abundance"]).max()) * 1.15))
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / f"global_basin_{basin}_abundance.png", dpi=dpi)
        plt.close(fig)

    fig, axes = plt.subplots(
        nrows=len(basin_labels),
        ncols=1,
        figsize=(7.0, 2.8 * len(basin_labels)),
        sharex=True,
        squeeze=False,
    )
    for row, basin in enumerate(basin_labels):
        frame = abundance[abundance["basin"] == basin]
        ax = axes[row, 0]
        ax.bar(
            frame["time"].astype(str),
            100.0 * frame["abundance"],
            color=color_map[basin],
            edgecolor="black",
            linewidth=0.5,
        )
        ax.set_ylabel(f"{basin}\n%", rotation=0, labelpad=25, va="center")
        ax.grid(axis="y", alpha=0.25)
    axes[-1, 0].set_xlabel("Time")
    fig.suptitle("Global basin abundance across observed time points", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    panel_name = f"global_basin_abundance_{len(basin_labels)}panels.png"
    fig.savefig(output_dir / panel_name, dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    import anndata
    import pandas as pd
    if args.n_basins is not None and args.n_basins < 1:
        raise ValueError("--n-basins must be positive")
    if args.contour_samples < 1:
        raise ValueError("--contour-samples must be positive")

    print(f"Loading AnnData: {args.data}")
    adata = anndata.read_h5ad(args.data)
    embedding = np.asarray(np.load(args.embedding), dtype=float)
    if embedding.shape[0] != adata.n_obs:
        raise ValueError(
            f"Embedding has {embedding.shape[0]} rows but AnnData has {adata.n_obs} cells"
        )

    basin_coords, basin_potential, basin_labels = load_selected_basins(
        args.basins, args.n_basins, args.u_max, args.basin_indices
    )
    assigned, assigned_distance = assign_cells(embedding, basin_coords)
    time_sortable, time_levels = numeric_time_values(adata)

    abundance = make_abundance_table(
        time_sortable, time_levels, assigned, basin_labels
    )
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    assignments = pd.DataFrame(
        {
            "cell_id": adata.obs_names.astype(str),
            "time": adata.obs["time"].astype(str).to_numpy(),
            "basin": [basin_labels[i] for i in assigned],
            "embedding_distance": assigned_distance,
        }
    )
    assignments.to_csv(output_dir / "cell_basin_assignments.csv", index=False)
    abundance.to_csv(output_dir / "basin_abundance.csv", index=False)

    selected = pd.DataFrame(
        {
            "basin": basin_labels,
            "x": basin_coords[:, 0],
            "y": basin_coords[:, 1],
            "z": basin_coords[:, 2],
            "U": basin_potential,
        }
    )
    selected.to_csv(output_dir / "selected_global_basins.csv", index=False)
    plot_basin_bars(abundance, basin_labels, output_dir, args.dpi)

    (
        feature_means,
        selected_emt_features_raw,
        selected_emt_features_z,
        selected_feature_table,
    ) = summarize_cell_features(adata, assigned, basin_labels, args.top_k, args.feature_names)
    feature_means.to_csv(output_dir / "basin_cell_feature_means.csv", index_label="basin")
    selected_emt_features_raw.to_csv(
        output_dir / "basin_average_emt_feature_matrix.csv", index_label="basin"
    )
    selected_emt_features_z.to_csv(
        output_dir / "basin_average_emt_feature_matrix_zscore.csv", index_label="basin"
    )
    selected_feature_table.to_csv(
        output_dir / "selected_emt_cell_features.csv", index=False
    )
    plot_basin_feature_matrix(selected_emt_features_z, output_dir, args.dpi)

    sampled_contours = sample_aligned_contours(
        adata,
        assigned,
        basin_labels,
        args.contour_points,
        args.contour_samples,
        args.seed,
    )
    np.savez(
        output_dir / "sampled_aligned_cell_contours.npz",
        **sampled_contours,
    )
    plot_sampled_contours(sampled_contours, output_dir, args.dpi)

    print(f"Selected basins: {', '.join(basin_labels)}")
    print(f"Saved outputs to: {output_dir}")
    print(
        f"Saved top-{args.top_k} basin-discriminating cell features and "
        f"up to {args.contour_samples} scale-preserving contours per basin."
    )
    print("\nAbundance by time point:")
    print(
        abundance.pivot(index="time", columns="basin", values="abundance")
        .mul(100.0)
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    main()
