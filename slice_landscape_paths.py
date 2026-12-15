#!/usr/bin/env python3
"""
For each of the 5 global least-action paths, compute the best-fit plane,
slice the 3D landscape U and force field F onto that plane, and plot
the 2D landscape with projected force field and path overlay.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path

# ========== Config ==========
SIM_DIR = Path("/root/autodl-tmp/morphology/sim")
FIGURE_DIR = Path("/root/autodl-tmp/morphology/figures")
EMBEDDING_PATH = Path("/root/autodl-tmp/morphology/data/umap_3d_embedding.npy")

PATHS_FILE = SIM_DIR / "least_action_paths_ot_global.npz"
U_FILE = SIM_DIR / "U_grid_3d_ot.npz"
F_FILE = SIM_DIR / "F_grid_3d_ot.npz"

SLICE_RESOLUTION = 150
SLICE_MARGIN = 0.3
QUIVER_STEP = 8

path_colors = ['#E63946', '#2A9D8F', '#264653', '#F4A261', '#6A0DAD']

# ========== Load data ==========

print("Loading data...")
paths_data = np.load(PATHS_FILE, allow_pickle=True)
paths = paths_data['paths']  # (10, 100, 3), 5 forward, 5 reverse
actions = paths_data['actions']
path_sequences = paths_data['path_sequences']
path_labels = paths_data['path_labels']
all_basins = paths_data['all_basins']  # (n_basins, 4): x, y, z, U
valid_indices = paths_data['valid_indices']

lap_global = np.load(SIM_DIR / "least_action_paths_ot_global_G4-G6.npz")
global_paths = lap_global["paths"]

U_data = np.load(U_FILE)
Ugrid = U_data['U']
xcent = U_data['xcent']
ycent = U_data['ycent']
zcent = U_data['zcent']

F_data = np.load(F_FILE)
Fx = F_data['Fx']
Fy = F_data['Fy']
Fz = F_data['Fz']

embedding = np.load(EMBEDDING_PATH)

print(f"  Paths: {paths.shape}")
print(f"  U grid: {Ugrid.shape}")
print(f"  F grid: Fx={Fx.shape}")


# ========== Helper functions ==========

def fit_plane(points):
    """
    Fit a best-fit plane to 3D points using PCA.
    Returns: center, e1, e2 (two orthonormal in-plane vectors), normal
    """
    center = points.mean(axis=0)
    centered = points - center
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    e1 = Vt[0]  # first principal component (most variance)
    e2 = Vt[1]  # second principal component
    normal = Vt[2]  # normal to the plane (least variance)
    return center, e1, e2, normal


def project_to_plane(points, center, e1, e2):
    """Project 3D points onto the plane, returning 2D coordinates."""
    centered = points - center
    u = centered @ e1
    v = centered @ e2
    return u, v


def trilinear_interp_numpy(grid, x_coords, y_coords, z_coords,
                           xcent, ycent, zcent):
    """
    Trilinear interpolation of a 3D grid at arbitrary points.
    Returns interpolated values (NaN for out-of-bounds).
    """
    nx, ny, nz = grid.shape
    dx = xcent[1] - xcent[0]
    dy = ycent[1] - ycent[0]
    dz = zcent[1] - zcent[0]

    # Fractional indices
    fx = (x_coords - xcent[0]) / dx
    fy = (y_coords - ycent[0]) / dy
    fz = (z_coords - zcent[0]) / dz

    # Integer indices
    ix0 = np.floor(fx).astype(int)
    iy0 = np.floor(fy).astype(int)
    iz0 = np.floor(fz).astype(int)

    # Bounds check
    valid = ((ix0 >= 0) & (ix0 < nx - 1) &
             (iy0 >= 0) & (iy0 < ny - 1) &
             (iz0 >= 0) & (iz0 < nz - 1))

    result = np.full(len(x_coords), np.nan, dtype=np.float32)
    if not valid.any():
        return result

    ix0v = ix0[valid]
    iy0v = iy0[valid]
    iz0v = iz0[valid]
    tx = (fx[valid] - ix0v).astype(np.float32)
    ty = (fy[valid] - iy0v).astype(np.float32)
    tz = (fz[valid] - iz0v).astype(np.float32)

    # Trilinear interpolation
    c000 = grid[ix0v, iy0v, iz0v]
    c001 = grid[ix0v, iy0v, iz0v + 1]
    c010 = grid[ix0v, iy0v + 1, iz0v]
    c011 = grid[ix0v, iy0v + 1, iz0v + 1]
    c100 = grid[ix0v + 1, iy0v, iz0v]
    c101 = grid[ix0v + 1, iy0v, iz0v + 1]
    c110 = grid[ix0v + 1, iy0v + 1, iz0v]
    c111 = grid[ix0v + 1, iy0v + 1, iz0v + 1]

    c00 = c000 * (1 - tx) + c100 * tx
    c01 = c001 * (1 - tx) + c101 * tx
    c10 = c010 * (1 - tx) + c110 * tx
    c11 = c011 * (1 - tx) + c111 * tx
    c0 = c00 * (1 - ty) + c10 * ty
    c1 = c01 * (1 - ty) + c11 * ty
    val = c0 * (1 - tz) + c1 * tz

    result[valid] = val
    return result


def slice_grid_on_plane(center, e1, e2, extent_u, extent_v, resolution,
                        xcent, ycent, zcent, Ugrid, Fx, Fy, Fz):
    """
    Sample U and F on a 2D grid lying on the plane defined by center, e1, e2.
    Returns: u_coords, v_coords, U_slice, Fu_slice, Fv_slice
    """
    u_lin = np.linspace(extent_u[0], extent_u[1], resolution)
    v_lin = np.linspace(extent_v[0], extent_v[1], resolution)
    uu, vv = np.meshgrid(u_lin, v_lin, indexing='ij')

    # Map 2D grid back to 3D
    pts_3d = (center[None, None, :]
              + uu[:, :, None] * e1[None, None, :]
              + vv[:, :, None] * e2[None, None, :])
    pts_flat = pts_3d.reshape(-1, 3)

    # Interpolate U
    U_vals = trilinear_interp_numpy(Ugrid, pts_flat[:, 0], pts_flat[:, 1],
                                    pts_flat[:, 2], xcent, ycent, zcent)
    U_slice = U_vals.reshape(resolution, resolution)

    # Interpolate F components
    Fx_vals = trilinear_interp_numpy(Fx, pts_flat[:, 0], pts_flat[:, 1],
                                     pts_flat[:, 2], xcent, ycent, zcent)
    Fy_vals = trilinear_interp_numpy(Fy, pts_flat[:, 0], pts_flat[:, 1],
                                     pts_flat[:, 2], xcent, ycent, zcent)
    Fz_vals = trilinear_interp_numpy(Fz, pts_flat[:, 0], pts_flat[:, 1],
                                     pts_flat[:, 2], xcent, ycent, zcent)

    # Project F onto the plane basis (e1, e2)
    F_3d = np.stack([Fx_vals, Fy_vals, Fz_vals], axis=1)  # (N, 3)
    Fu_vals = F_3d @ e1  # component along e1
    Fv_vals = F_3d @ e2  # component along e2
    Fu_slice = Fu_vals.reshape(resolution, resolution)
    Fv_slice = Fv_vals.reshape(resolution, resolution)

    return u_lin, v_lin, U_slice, Fu_slice, Fv_slice


# ========== Plot each pathway ==========

print("\nComputing best-fit planes and slicing landscape for each path...")

for pi in range(5):
    fig, ax = plt.subplots(1, 1, figsize=(16, 14))
    path = paths[pi]  # (100, 3)
    label = path_labels[pi]
    action = actions[pi]
    seq = path_sequences[pi]
    
    # Fit best-fit plane to path points
    center, e1, e2, normal = fit_plane(path)
    print(f"    Center: ({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f})")
    print(f"    Normal: ({normal[0]:.3f}, {normal[1]:.3f}, {normal[2]:.3f})")
    
    # Project path onto plane to determine extent
    path_u, path_v = project_to_plane(path, center, e1, e2)
    u_range = path_u.max() - path_u.min()
    v_range = path_v.max() - path_v.min()
    extent_u = (path_u.min() - SLICE_MARGIN * u_range,
                path_u.max() + SLICE_MARGIN * u_range)
    extent_v = (path_v.min() - SLICE_MARGIN * v_range,
                path_v.max() + SLICE_MARGIN * v_range)
    
    # Slice U and F on the plane
    u_lin, v_lin, U_slice, Fu_slice, Fv_slice = slice_grid_on_plane(
        center, e1, e2, extent_u, extent_v, SLICE_RESOLUTION,
        xcent, ycent, zcent, Ugrid, Fx, Fy, Fz
    )

    # Project basins involved in this path
    basin_coords = np.array([[all_basins[i, 0], all_basins[i, 1], all_basins[i, 2]]
                             for i in seq])
    basin_u, basin_v = project_to_plane(basin_coords, center, e1, e2)

    # Project nearby embedding points onto plane for context
    # Keep points within some distance of the plane
    emb_centered = embedding - center
    dist_to_plane = np.abs(emb_centered @ normal)
    plane_thickness = 0.3
    near_plane = dist_to_plane < plane_thickness
    emb_u, emb_v = project_to_plane(embedding[near_plane], center, e1, e2)

    # Landscape U with path
    # Clip U for visualization
    U_plot = U_slice.copy()
    valid_U = np.isfinite(U_plot)
    if valid_U.any():
        vmin = np.nanpercentile(U_plot[valid_U], 5)
        vmax = np.nanpercentile(U_plot[valid_U], 85)
        U_plot = np.clip(U_plot, vmin, vmax)

    im = ax.pcolormesh(u_lin, v_lin, U_plot.T, cmap='RdYlBu_r',
                       shading='auto', rasterized=True)
    cbar = plt.colorbar(im, ax=ax, shrink=0.3)
    cbar.ax.tick_params(labelsize=48)
    cbar.set_label(r"$U = -\log p_{ss}$", fontsize=48)

    # Force field on plane
    # Quiver plot of in-plane force field
    qs = QUIVER_STEP
    u_q = u_lin[::qs]
    v_q = v_lin[::qs]
    Fu_q = Fu_slice[::qs, ::qs]
    Fv_q = Fv_slice[::qs, ::qs]

    # Mask NaN
    valid_F = np.isfinite(Fu_q) & np.isfinite(Fv_q)
    Fu_q = np.where(valid_F, Fu_q, 0)
    Fv_q = np.where(valid_F, Fv_q, 0)

    uu_q, vv_q = np.meshgrid(u_q, v_q, indexing='ij')
    mag = np.sqrt(Fu_q**2 + Fv_q**2)
    ax.quiver(uu_q, vv_q, Fu_q, Fv_q, mag, cmap='coolwarm',
              scale=None, width=0.003, alpha=0.8)
    
    # Basins
    for bi, idx in enumerate(seq):
        marker = 'o'
        size = 400
        ax.scatter(basin_u[bi], basin_v[bi], s=size, c=path_colors[pi],
                   marker=marker, edgecolors='black', linewidths=1.5, zorder=10)
        ax.annotate(f'G{idx+1}', (basin_u[bi] + 0.05, basin_v[bi] + 0.05),
                    fontsize=48, fontweight='bold', color='black', zorder=11)

    # forward Path
    ax.plot(path_u, path_v, color="red", linewidth=5, zorder=5)
    # Arrow at midpoint
    mid = len(path_u) // 2
    du = path_u[mid + 1] - path_u[mid - 1]
    dv = path_v[mid + 1] - path_v[mid - 1]
    ax.annotate('', xy=(path_u[mid] + du*0.3, path_v[mid] + dv*0.3),
                xytext=(path_u[mid], path_v[mid]),
                arrowprops=dict(arrowstyle='->', color="red", lw=5))
    # reverse Path
    xi = pi + 5
    path = paths[xi]
    label = path_labels[xi]
    action = actions[xi]
    seq = path_sequences[xi]
    path_u, path_v = project_to_plane(path, center, e1, e2)
    ax.plot(path_u, path_v, color="orange", linewidth=5, zorder=5)
    mid = len(path_u) // 2
    du = path_u[mid + 1] - path_u[mid - 1]
    dv = path_v[mid + 1] - path_v[mid - 1]
    ax.annotate('', xy=(path_u[mid] + du*0.3, path_v[mid] + dv*0.3),
                xytext=(path_u[mid], path_v[mid]),
                arrowprops=dict(arrowstyle='->', color="orange", lw=5))

    
    path = global_paths[0]  # (100, 3)
    # Project path onto plane to determine extent
    path_u, path_v = project_to_plane(path, center, e1, e2)
    # forward Path
    ax.plot(path_u, path_v, color="red", linewidth=5, zorder=5)
    # Arrow at midpoint
    mid = len(path_u) // 2
    du = path_u[mid + 1] - path_u[mid - 1]
    dv = path_v[mid + 1] - path_v[mid - 1]
    ax.annotate('', xy=(path_u[mid] + du*0.3, path_v[mid] + dv*0.3),
                xytext=(path_u[mid], path_v[mid]),
                arrowprops=dict(arrowstyle='->', color="red", lw=5))
    # reverse Path
    path = global_paths[1]
    path_u, path_v = project_to_plane(path, center, e1, e2)
    ax.plot(path_u, path_v, color="orange", linewidth=5, zorder=5)
    mid = len(path_u) // 2
    du = path_u[mid + 1] - path_u[mid - 1]
    dv = path_v[mid + 1] - path_v[mid - 1]
    ax.annotate('', xy=(path_u[mid] + du*0.3, path_v[mid] + dv*0.3),
                xytext=(path_u[mid], path_v[mid]),
                arrowprops=dict(arrowstyle='->', color="orange", lw=5))

    # ax.set_title(f'Landscape slice: {label}\n(action={action:.4f})', fontsize=11)
    ax.set_xlabel(r'Plane coordinate $u$', fontsize=36)
    ax.set_ylabel(r'Plane coordinate $v$', fontsize=36)
    # ax.set_aspect('equal')
    plt.axis("off")
    plt.tight_layout()
    out_path = FIGURE_DIR / f"slice_landscape_path{pi+1}.png"
    plt.savefig(out_path, dpi=300, bbox_inches='tight', transparent=True)
    plt.close()
    print(f"    Saved: {out_path}")

lap_global = np.load(SIM_DIR / "least_action_paths_ot_global_G4-G6.npz")
paths = lap_global["paths"]
actions = lap_global['actions']
path_sequences = lap_global['path_sequences']

for pi in range(1):
    fig, ax = plt.subplots(1, 1, figsize=(16, 14))
    path = paths[pi]  # (100, 3)
    label = path_labels[pi]
    action = actions[pi]
    seq = path_sequences[pi]

    
    # Fit best-fit plane to path points
    center, e1, e2, normal = fit_plane(path)
    print(f"    Center: ({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f})")
    print(f"    Normal: ({normal[0]:.3f}, {normal[1]:.3f}, {normal[2]:.3f})")
    
    # Project path onto plane to determine extent
    path_u, path_v = project_to_plane(path, center, e1, e2)
    u_range = path_u.max() - path_u.min()
    v_range = path_v.max() - path_v.min()
    extent_u = (path_u.min() - SLICE_MARGIN * u_range,
                path_u.max() + SLICE_MARGIN * u_range)
    extent_v = (path_v.min() - SLICE_MARGIN * v_range,
                path_v.max() + SLICE_MARGIN * v_range)
    
    # Slice U and F on the plane
    u_lin, v_lin, U_slice, Fu_slice, Fv_slice = slice_grid_on_plane(
        center, e1, e2, extent_u, extent_v, SLICE_RESOLUTION,
        xcent, ycent, zcent, Ugrid, Fx, Fy, Fz
    )

    # Project nearby embedding points onto plane for context
    # Keep points within some distance of the plane
    emb_centered = embedding - center
    dist_to_plane = np.abs(emb_centered @ normal)
    plane_thickness = 0.3
    near_plane = dist_to_plane < plane_thickness
    emb_u, emb_v = project_to_plane(embedding[near_plane], center, e1, e2)

    # Landscape U with path
    # Clip U for visualization
    U_plot = U_slice.copy()
    valid_U = np.isfinite(U_plot)
    if valid_U.any():
        vmin = np.nanpercentile(U_plot[valid_U], 5)
        vmax = np.nanpercentile(U_plot[valid_U], 85)
        U_plot = np.clip(U_plot, vmin, vmax)

    im = ax.pcolormesh(u_lin, v_lin, U_plot.T, cmap='RdYlBu_r',
                       shading='auto', rasterized=True)
    cbar = plt.colorbar(im, ax=ax, shrink=0.3)
    cbar.ax.tick_params(labelsize=48)
    cbar.set_label(r"$U = -\log p_{ss}$", fontsize=48)

    # Force field on plane
    # Quiver plot of in-plane force field
    qs = QUIVER_STEP
    u_q = u_lin[::qs]
    v_q = v_lin[::qs]
    Fu_q = Fu_slice[::qs, ::qs]
    Fv_q = Fv_slice[::qs, ::qs]

    # Mask NaN
    valid_F = np.isfinite(Fu_q) & np.isfinite(Fv_q)
    Fu_q = np.where(valid_F, Fu_q, 0)
    Fv_q = np.where(valid_F, Fv_q, 0)

    uu_q, vv_q = np.meshgrid(u_q, v_q, indexing='ij')
    mag = np.sqrt(Fu_q**2 + Fv_q**2)
    ax.quiver(uu_q, vv_q, Fu_q, Fv_q, mag, cmap='coolwarm',
              scale=None, width=0.003, alpha=0.8)
    
    # Basins
    # Project basins involved in this path
    basin_coords = np.array([[all_basins[i, 0], all_basins[i, 1], all_basins[i, 2]]
                             for i in seq])
    basin_u, basin_v = project_to_plane(basin_coords, center, e1, e2)
    for bi, idx in enumerate(seq):
        marker = 'o'
        size = 400
        ax.scatter(basin_u[bi], basin_v[bi], s=size, c=path_colors[pi],
                   marker=marker, edgecolors='black', linewidths=1.5, zorder=10)
        ax.annotate(f'G{idx+1}', (basin_u[bi] + 0.05, basin_v[bi] + 0.05),
                    fontsize=48, fontweight='bold', color='black', zorder=11)

    # forward Path
    ax.plot(path_u, path_v, color="red", linewidth=5, zorder=5)
    # Arrow at midpoint
    mid = len(path_u) // 2
    du = path_u[mid + 1] - path_u[mid - 1]
    dv = path_v[mid + 1] - path_v[mid - 1]
    ax.annotate('', xy=(path_u[mid] + du*0.3, path_v[mid] + dv*0.3),
                xytext=(path_u[mid], path_v[mid]),
                arrowprops=dict(arrowstyle='->', color="red", lw=5))
    # reverse Path
    xi = pi + 1
    path = paths[xi]
    label = path_labels[xi]
    action = actions[xi]
    seq = path_sequences[xi]
    path_u, path_v = project_to_plane(path, center, e1, e2)
    ax.plot(path_u, path_v, color="orange", linewidth=5, zorder=5)
    mid = len(path_u) // 2
    du = path_u[mid + 1] - path_u[mid - 1]
    dv = path_v[mid + 1] - path_v[mid - 1]
    ax.annotate('', xy=(path_u[mid] + du*0.3, path_v[mid] + dv*0.3),
                xytext=(path_u[mid], path_v[mid]),
                arrowprops=dict(arrowstyle='->', color="orange", lw=5))


    # ax.set_title(f'Landscape slice: {label}\n(action={action:.4f})', fontsize=11)
    ax.set_xlabel(r'Plane coordinate $u$', fontsize=36)
    ax.set_ylabel(r'Plane coordinate $v$', fontsize=36)
    # ax.set_aspect('equal')
    plt.axis("off")
    plt.tight_layout()
    out_path = FIGURE_DIR / f"global_slice_landscape_path{pi+1}.png"
    plt.savefig(out_path, dpi=300, bbox_inches='tight', transparent=True)
    plt.close()
    print(f"    Saved: {out_path}")

print("\nDone!")
