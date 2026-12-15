#!/usr/bin/env python3
"""
Compute least-action paths through global basins.

Outputs:
  1. Pairwise distances between all global basins
  2. Distances between global basins and data centroids at each time point
  3. Complete least-action paths for 5 sequences: G5 → (G7,G3,G6,G1,G8) → G2 → G4
"""

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
from scipy.ndimage import gaussian_filter, minimum_filter
import anndata

# ========== Config ==========
SIM_DIR = Path("/root/autodl-tmp/morphology/sim")
F_PATH = SIM_DIR / "F_grid_3d_ot.npz"
U_PATH = SIM_DIR / "U_grid_3d_ot.npz"
EMBEDDING_PATH = Path("/root/autodl-tmp/morphology/data/umap_3d_embedding.npy")
DATA_PATH = Path("/root/autodl-tmp/morphology/data/cell_data_FGW.h5ad")

ELEV = 20
AZIM = 243

POINTS_PER_SEGMENT = 34  # per segment including endpoints
N_ITERS = 1000
LR = 1e-2
ALPHA_SMOOTH = 5e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ========== Load grids ==========

print("\nLoading grids...")
F_data = np.load(F_PATH)
U_data = np.load(U_PATH)

x = F_data['xcent'].astype(np.float32)
y = F_data['ycent'].astype(np.float32)
z = F_data['zcent'].astype(np.float32)
Fx = F_data['Fx'].astype(np.float32)
Fy = F_data['Fy'].astype(np.float32)
Fz = F_data['Fz'].astype(np.float32)
Ugrid = U_data['U'].astype(np.float32)

print("Loading embedding and time labels...")
embedding = np.load(EMBEDDING_PATH)
adata = anndata.read_h5ad(DATA_PATH)
time_obs = adata.obs["time"]
time_numeric = time_obs.astype(str).astype(float) if time_obs.dtype.name == "category" else time_obs
unique_times = sorted(time_numeric.unique())
time_min, time_max = time_numeric.min(), time_numeric.max()


# ========== Find global basins ==========

def find_global_basins(Ugrid, x, y, z, max_basins=10, smooth_sigma=1.0,
                       min_filter_size=5, min_separation=4):
    U_smooth = gaussian_filter(Ugrid, sigma=smooth_sigma)
    local_min = np.isclose(U_smooth, minimum_filter(U_smooth, size=min_filter_size, mode='nearest'))
    finite = np.isfinite(U_smooth)
    coords = np.argwhere(local_min & finite)

    candidates = []
    for i, j, k in coords:
        candidates.append((float(U_smooth[i, j, k]), int(i), int(j), int(k)))
    candidates.sort(key=lambda t: t[0])

    chosen = []
    for val, i, j, k in candidates:
        too_close = False
        for _, ci, cj, ck in chosen:
            if max(abs(i - ci), abs(j - cj), abs(k - ck)) < min_separation:
                too_close = True
                break
        if too_close:
            continue
        chosen.append((val, i, j, k))
        if len(chosen) >= max_basins:
            break

    basins = []
    for val, i, j, k in chosen:
        basins.append({
            'U': val, 'x': float(x[i]), 'y': float(y[j]), 'z': float(z[k]),
        })
    return basins


print("\nFinding global basins...")
global_basins = find_global_basins(Ugrid, x, y, z, max_basins=10,
                                   smooth_sigma=1.0, min_filter_size=5,
                                   min_separation=4)

# Filter to valid basins (U < 20)
valid_indices = [i for i, b in enumerate(global_basins) if b['U'] < 20.0]
print(f"  Found {len(valid_indices)} valid global basins:")
for i in valid_indices:
    b = global_basins[i]
    print(f"    G{i+1}: U={b['U']:.4f} at ({b['x']:+.3f}, {b['y']:+.3f}, {b['z']:+.3f})")


# ========== Distance matrices ==========

basin_coords = np.array([[global_basins[i]['x'], global_basins[i]['y'], global_basins[i]['z']]
                         for i in valid_indices])
n_valid = len(valid_indices)

# 1. Pairwise distances between global basins
print(f"\n{'='*60}")
print("Pairwise Euclidean distances between global basins:")
print(f"\n{'='*60}")
header = "        " + "".join(f"  G{valid_indices[j]+1:<3d} " for j in range(n_valid))
print(header)
print("       " + "-" * (n_valid * 7))
dist_matrix = np.zeros((n_valid, n_valid))
for i in range(n_valid):
    row = f"  G{valid_indices[i]+1:<2d}  |"
    for j in range(n_valid):
        dist = np.linalg.norm(basin_coords[i] - basin_coords[j])
        dist_matrix[i, j] = dist
        row += f" {dist:.2f} " if i != j else "   --  "
    row += f"  U={global_basins[valid_indices[i]]['U']:.3f}"
    print(row)

np.save(SIM_DIR / "global_basin_dist_matrix.npy", dist_matrix)
print(f"distance matrix is saved in {SIM_DIR / 'global_basin_dist_matrix.npy'}")
# 2. Distances between basins and data centroids
print(f"\n{'='*60}")
print("Distances between global basins and data centroids:")
print(f"{'='*60}")
centroids = []
for t in unique_times:
    mask = time_numeric == t
    centroids.append(embedding[mask].mean(axis=0))
centroids = np.array(centroids)

header = "        " + "".join(f" t={int(t):2d}  " for t in unique_times)
print(header)
print("       " + "-" * (len(unique_times) * 7))
time_dist_matrix = np.zeros((n_valid, len(unique_times)))
for i in range(n_valid):
    row = f"  G{valid_indices[i]+1:<2d}  |"
    for j in range(len(unique_times)):
        dist = np.linalg.norm(basin_coords[i] - centroids[j])
        time_dist_matrix[i, j] = dist
        row += f" {dist:.2f} "
    row += f"  U={global_basins[valid_indices[i]]['U']:.3f}"
    print(row)

print("\n  Nearest basin to each time-point centroid:")
for j, t in enumerate(unique_times):
    dists = np.linalg.norm(basin_coords - centroids[j], axis=1)
    best = np.argmin(dists)
    print(f"    t={t:5.1f}: G{valid_indices[best]+1} (dist={dists[best]:.3f})")

np.save(SIM_DIR / "global_basin_time_point_centroid_dist_matrix.npy", time_dist_matrix)
print(
    "distance matrix is saved in "
    f"{SIM_DIR / 'global_basin_time_point_centroid_dist_matrix.npy'}"
)

# ========== Trilinear interpolation ==========

def trilinear_interp(vf, points, mins, maxs, steps):
    nx, ny, nz, _ = vf.shape
    xmin, ymin, zmin = mins[0], mins[1], mins[2]
    dx, dy, dz = steps[0], steps[1], steps[2]

    px = points[..., 0].clamp(xmin, maxs[0])
    py = points[..., 1].clamp(ymin, maxs[1])
    pz = points[..., 2].clamp(zmin, maxs[2])

    fx = (px - xmin) / dx
    fy = (py - ymin) / dy
    fz = (pz - zmin) / dz

    ix0 = torch.floor(fx).long().clamp(0, nx - 2)
    iy0 = torch.floor(fy).long().clamp(0, ny - 2)
    iz0 = torch.floor(fz).long().clamp(0, nz - 2)
    ix1, iy1, iz1 = ix0 + 1, iy0 + 1, iz0 + 1

    tx = (fx - ix0.float()).unsqueeze(-1)
    ty = (fy - iy0.float()).unsqueeze(-1)
    tz = (fz - iz0.float()).unsqueeze(-1)

    c000 = vf[ix0, iy0, iz0]; c001 = vf[ix0, iy0, iz1]
    c010 = vf[ix0, iy1, iz0]; c011 = vf[ix0, iy1, iz1]
    c100 = vf[ix1, iy0, iz0]; c101 = vf[ix1, iy0, iz1]
    c110 = vf[ix1, iy1, iz0]; c111 = vf[ix1, iy1, iz1]

    c00 = c000 * (1 - tx) + c100 * tx
    c01 = c001 * (1 - tx) + c101 * tx
    c10 = c010 * (1 - tx) + c110 * tx
    c11 = c011 * (1 - tx) + c111 * tx
    c0 = c00 * (1 - ty) + c10 * ty
    c1 = c01 * (1 - ty) + c11 * ty
    return c0 * (1 - tz) + c1 * tz


# ========== Complete least-action paths ==========
# 5 paths, each: G5 → intermediate → G2 → G4
# Intermediates: G7, G3, G6, G1, G8
# Each path has 3 segments: G5→Gi, Gi→G2, G2→G4

path_sequences = [
    [3, 0, 7, 5],  # G4 → G1 → G8 → G6 (0-indexed)
    [3, 1, 7, 5],  # G4 → G2 → G8 → G6
    [3, 2, 7, 5],  # G4 → G3 → G8 → G6
    [3, 4, 7, 5],  # G4 → G5 → G8 → G6
    [3, 6, 7, 5],  # G4 → G7 → G8 → G6
]
reverse_path_sequences = [
    [5, 7, 0, 3],  # G6 → G8 → G1 → G4
    [5, 7, 1, 3],  # G6 → G8 → G2 → G4
    [5, 7, 2, 3],  # G6 → G8 → G3 → G4
    [5, 7, 4, 3],  # G6 → G8 → G5 → G4
    [5, 7, 6, 3],  # G6 → G8 → G7 → G4
]
path_labels = [
    "G4→G1→G8→G6",
    "G4→G2→G8→G6",
    "G4→G3→G8→G6",
    "G4→G5→G8→G6",
    "G4→G7→G8→G6",
]
reverse_path_labels = [
    "G6→G8→G1→G4",
    "G6→G8→G2→G4",
    "G6→G8→G3→G4",
    "G6→G8→G5→G4",
    "G6→G8→G7→G4",
]

print(f"\n{'='*60}")
print("Optimizing 5 complete least-action paths:")
print("  Each path: G4 → intermediate → G8 → G6")
print(f"{'='*60}")

vf = torch.from_numpy(np.stack([Fx, Fy, Fz], axis=-1)).to(device)
mins_t = torch.tensor([x.min(), y.min(), z.min()], device=device)
maxs_t = torch.tensor([x.max(), y.max(), z.max()], device=device)
steps_t = torch.tensor([x[1]-x[0], y[1]-y[0], z[1]-z[0]], device=device)

n_segments = 3  # 3 segments per path
K_seg = POINTS_PER_SEGMENT
K_total = n_segments * (K_seg - 1) + 1

all_paths = []
all_actions = []
all_segment_actions = []

def optimize_3d_onsager_machlup_path(
    seq,
    global_basins,
    vf,
    mins_t,
    maxs_t,
    steps_t,
    trilinear_interp,
    K_seg=30,
    N_ITERS=2000,
    LR=5e-3,
    ALPHA_SMOOTH=1e-2,
    D=1.0,
    T=1.0,
    device=None,
    print_every=200,
):
    """
    Optimize a 3D path through fixed waypoints using the
    Onsager–Machlup action

        S = integral [
            ||dX/dt - V(X)||^2 / (4D)
            + 0.5 * div(V)(X)
        ] dt

    corresponding to

        dX_t = V(X_t) dt + sqrt(2D) dW_t.

    Parameters
    ----------
    seq : sequence of int
        Indices into global_basins. All selected basins are fixed waypoints.
    global_basins : sequence of dict
        Each entry must contain keys "x", "y", and "z".
    vf : torch.Tensor
        Vector field with shape (nx, ny, nz, 3).
    mins_t, maxs_t : torch.Tensor
        Domain bounds, each with shape (3,).
    steps_t : torch.Tensor
        Uniform grid spacings [dx, dy, dz].
    trilinear_interp : callable
        Function called as

            trilinear_interp(field, points, mins_t, maxs_t, steps_t)

        where points has shape (batch, n_points, 3). It must support
        scalar fields represented with shape (nx, ny, nz, 1).
    K_seg : int
        Number of points per segment, including both endpoints.
    N_ITERS : int
        Number of Adam iterations.
    LR : float
        Adam learning rate.
    ALPHA_SMOOTH : float
        Weight of the numerical smoothness regularizer. This regularizer
        is not part of the Onsager–Machlup action.
    D : float
        Scalar diffusion coefficient in sqrt(2D) dW.
    T : float
        Fixed total transition time.
    device : torch.device or str, optional
        Computation device.
    print_every : int
        Logging interval. Set to 0 to disable intermediate logging.

    Returns
    -------
    path_np : np.ndarray
        Optimized path with shape (K_total, 3).
    final_action : float
        Final Onsager–Machlup action.
    diagnostics : dict
        Quadratic, divergence, smoothness, loss, dt, iteration data, and
        action components for each consecutive basin pair.

    Notes
    -----
    The code assumes:
      1. vf axes are ordered as (x, y, z, vector_component).
      2. The spatial grid is uniformly spaced.
      3. Every waypoint is fixed during optimization.
      4. The diffusion is additive and isotropic.
    """
    if device is None:
        device = vf.device if torch.is_tensor(vf) else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device)

    if len(seq) < 2:
        raise ValueError("seq must contain at least two basin indices.")
    if K_seg < 3:
        raise ValueError("K_seg must be at least 3.")
    if N_ITERS < 1:
        raise ValueError("N_ITERS must be positive.")
    if LR <= 0:
        raise ValueError("LR must be positive.")
    if ALPHA_SMOOTH < 0:
        raise ValueError("ALPHA_SMOOTH cannot be negative.")
    if D <= 0:
        raise ValueError("D must be positive.")
    if T <= 0:
        raise ValueError("T must be positive.")

    # Ensure tensors use a common device and floating-point type.
    vf = torch.as_tensor(vf, dtype=torch.float32, device=device)
    mins_t = torch.as_tensor(
        mins_t, dtype=torch.float32, device=device
    ).reshape(3)
    maxs_t = torch.as_tensor(
        maxs_t, dtype=torch.float32, device=device
    ).reshape(3)
    steps_t = torch.as_tensor(
        steps_t, dtype=torch.float32, device=device
    ).reshape(3)

    if vf.ndim != 4 or vf.shape[-1] != 3:
        raise ValueError(
            "vf must have shape (nx, ny, nz, 3); "
            f"received {tuple(vf.shape)}."
        )
    if min(vf.shape[:3]) < 2:
        raise ValueError(
            "Each spatial dimension of vf must contain at least 2 cells."
        )
    if torch.any(steps_t <= 0):
        raise ValueError("All spatial grid steps must be positive.")
    if torch.any(maxs_t <= mins_t):
        raise ValueError("Every maxs_t entry must exceed mins_t.")

    # Replace invalid vector-field values before derivatives/interpolation.
    vf = torch.nan_to_num(vf, nan=0.0, posinf=0.0, neginf=0.0)

    waypoints = np.array(
        [
            [
                global_basins[i]["x"],
                global_basins[i]["y"],
                global_basins[i]["z"],
            ]
            for i in seq
        ],
        dtype=np.float32,
    )
    waypoints_t = torch.as_tensor(
        waypoints, dtype=torch.float32, device=device
    )

    if not torch.isfinite(waypoints_t).all():
        raise ValueError("All waypoint coordinates must be finite.")
    if torch.any(waypoints_t < mins_t) or torch.any(
        waypoints_t > maxs_t
    ):
        raise ValueError(
            "At least one waypoint lies outside the vector-field domain."
        )

    n_segments = len(seq) - 1
    K_total = n_segments * (K_seg - 1) + 1
    dt = float(T) / (K_total - 1)

    # Compute div(V) = dVx/dx + dVy/dy + dVz/dz directly in PyTorch.
    # torch.gradient preserves the vector field's device.
    edge_order = 2 if min(vf.shape[:3]) >= 3 else 1

    dVx_dx = torch.gradient(
        vf[..., 0],
        spacing=(float(steps_t[0].item()),),
        dim=(0,),
        edge_order=edge_order,
    )[0]
    dVy_dy = torch.gradient(
        vf[..., 1],
        spacing=(float(steps_t[1].item()),),
        dim=(1,),
        edge_order=edge_order,
    )[0]
    dVz_dz = torch.gradient(
        vf[..., 2],
        spacing=(float(steps_t[2].item()),),
        dim=(2,),
        edge_order=edge_order,
    )[0]

    div_vf = torch.nan_to_num(
        dVx_dx + dVy_dy + dVz_dz,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).unsqueeze(-1)

    # Initialize each segment by linearly interpolating between its fixed
    # waypoints. Only interior points become trainable parameters.
    segment_interiors = []

    for seg in range(n_segments):
        t_lin = torch.linspace(
            0.0,
            1.0,
            K_seg,
            dtype=torch.float32,
            device=device,
        ).reshape(K_seg, 1)

        segment_path = (
            (1.0 - t_lin) * waypoints_t[seg]
            + t_lin * waypoints_t[seg + 1]
        )
        segment_interiors.append(segment_path[1:-1])

    mid_init = torch.cat(segment_interiors, dim=0)
    mid = torch.nn.Parameter(mid_init.clone())
    optimizer = torch.optim.Adam([mid], lr=LR)

    def assemble_path(interior_points):
        """Assemble one path without duplicating shared waypoints."""
        pieces = []
        offset = 0
        n_interior = K_seg - 2

        for seg in range(n_segments):
            pieces.append(waypoints_t[seg:seg + 1])
            pieces.append(
                interior_points[offset:offset + n_interior]
            )
            offset += n_interior

        pieces.append(waypoints_t[-1:])
        path = torch.cat(pieces, dim=0)

        if path.shape != (K_total, 3):
            raise RuntimeError(
                f"Expected path shape {(K_total, 3)}, "
                f"received {tuple(path.shape)}."
            )

        return path

    def evaluate_action(path):
        """
        Evaluate midpoint-discretized OM action.

        Parameters
        ----------
        path : torch.Tensor
            Shape (K_total, 3).

        Returns
        -------
        Dictionary containing differentiable scalar tensors.
        """
        path_batched = path.unsqueeze(0)

        midpoints = 0.5 * (
            path_batched[:, 1:] + path_batched[:, :-1]
        )

        velocity = (
            path_batched[:, 1:] - path_batched[:, :-1]
        ) / dt

        vector_values = trilinear_interp(
            vf,
            midpoints,
            mins_t,
            maxs_t,
            steps_t,
        )

        divergence_values = trilinear_interp(
            div_vf,
            midpoints,
            mins_t,
            maxs_t,
            steps_t,
        )

        if vector_values.shape != midpoints.shape:
            raise RuntimeError(
                "Vector interpolation returned shape "
                f"{tuple(vector_values.shape)} instead of "
                f"{tuple(midpoints.shape)}."
            )

        # Accommodate interpolation routines that remove the final
        # singleton dimension for scalar fields.
        if divergence_values.ndim == 3:
            divergence_values = divergence_values.squeeze(-1)

        expected_scalar_shape = midpoints.shape[:2]
        if divergence_values.shape != expected_scalar_shape:
            raise RuntimeError(
                "Divergence interpolation returned shape "
                f"{tuple(divergence_values.shape)} instead of "
                f"{tuple(expected_scalar_shape)}."
            )

        residual = velocity - vector_values

        quadratic_density = residual.square().sum(dim=-1) / (4.0 * D)
        divergence_density = 0.5 * divergence_values

        quadratic_action = dt * quadratic_density.sum()
        divergence_action = dt * divergence_density.sum()
        om_action = quadratic_action + divergence_action

        second_difference = (
            path_batched[:, 2:]
            - 2.0 * path_batched[:, 1:-1]
            + path_batched[:, :-2]
        )
        smoothness = second_difference.square().sum()

        total_loss = om_action + ALPHA_SMOOTH * smoothness

        return {
            "loss": total_loss,
            "om": om_action,
            "quadratic": quadratic_action,
            "divergence": divergence_action,
            "smoothness": smoothness,
        }

    history = []

    for iteration in range(1, N_ITERS + 1):
        optimizer.zero_grad(set_to_none=True)

        path = assemble_path(mid)
        values = evaluate_action(path)

        if not torch.isfinite(values["loss"]):
            raise FloatingPointError(
                f"Non-finite loss encountered at iteration {iteration}."
            )

        values["loss"].backward()
        optimizer.step()

        # Keep trainable points inside the interpolation domain.
        with torch.no_grad():
            mid.copy_(torch.maximum(torch.minimum(mid, maxs_t), mins_t))

        if (
            iteration == 1
            or iteration == N_ITERS
            or (print_every > 0 and iteration % print_every == 0)
        ):
            record = {
                "iteration": iteration,
                "action": float(values["om"].detach().item()),
                "quadratic": float(
                    values["quadratic"].detach().item()
                ),
                "divergence": float(
                    values["divergence"].detach().item()
                ),
                "smoothness": float(
                    values["smoothness"].detach().item()
                ),
                "loss": float(values["loss"].detach().item()),
            }
            history.append(record)

            if print_every > 0:
                print(
                    f"iter {iteration:5d}/{N_ITERS}: "
                    f"OM={record['action']:.6f}, "
                    f"quadratic={record['quadratic']:.6f}, "
                    f"divergence={record['divergence']:.6f}, "
                    f"loss={record['loss']:.6f}"
                )

    # Re-evaluate after the final optimizer step.
    with torch.no_grad():
        final_path = assemble_path(mid)
        final_values = evaluate_action(final_path)

        path_np = (
            final_path.detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        final_action = float(final_values["om"].item())

        segment_actions = []
        for segment_idx in range(n_segments):
            start = segment_idx * (K_seg - 1)
            stop = start + K_seg
            segment_values = evaluate_action(final_path[start:stop])
            segment_actions.append({
                "from_basin": int(seq[segment_idx]),
                "to_basin": int(seq[segment_idx + 1]),
                "action": float(segment_values["om"].item()),
                "quadratic_action": float(
                    segment_values["quadratic"].item()
                ),
                "divergence_action": float(
                    segment_values["divergence"].item()
                ),
            })

        diagnostics = {
            "quadratic_action": float(
                final_values["quadratic"].item()
            ),
            "divergence_action": float(
                final_values["divergence"].item()
            ),
            "smoothness": float(
                final_values["smoothness"].item()
            ),
            "regularized_loss": float(
                final_values["loss"].item()
            ),
            "dt": dt,
            "total_time": float(T),
            "diffusion": float(D),
            "n_points": K_total,
            "n_segments": n_segments,
            "segment_actions": segment_actions,
            "history": history,
        }

    return path_np, final_action, diagnostics

print(f"\n{'='*60}")
print("Optimizing 5 forward + 5 reverse complete least-action paths:")

all_path_sequences = path_sequences + reverse_path_sequences
all_path_labels = path_labels + reverse_path_labels

for pi, (seq, label) in enumerate(zip(all_path_sequences, all_path_labels)):
    print(f"\n  Path {pi+1}: {label}")
    path_np, final_action, diagnostics = optimize_3d_onsager_machlup_path(
        seq=seq,
        global_basins=global_basins,
        vf=vf,
        mins_t=mins_t,
        maxs_t=maxs_t,
        steps_t=steps_t,
        trilinear_interp=trilinear_interp,
        K_seg=K_seg,
        N_ITERS=N_ITERS,
        LR=LR,
        ALPHA_SMOOTH=ALPHA_SMOOTH,
        D=1.0,
        T=1.0,
        device=device,
        print_every=200,
    )

    all_paths.append(path_np)
    all_actions.append(final_action)
    all_segment_actions.append(diagnostics["segment_actions"])
    print(
        f"    Final OM action: {final_action:.6f} "
        f"(quadratic={diagnostics['quadratic_action']:.6f}, "
        f"divergence={diagnostics['divergence_action']:.6f})"
    )
    print("    Basin-pair actions after final optimizer step:")
    for segment_action in diagnostics["segment_actions"]:
        from_label = "G" + str(segment_action["from_basin"] + 1)
        to_label = "G" + str(segment_action["to_basin"] + 1)
        print(
            f"      {from_label}->{to_label}: "
            f"{segment_action['action']:.6f} "
            f"(quadratic={segment_action['quadratic_action']:.6f}, "
            f"divergence={segment_action['divergence_action']:.6f})"
        )

paths = np.stack(all_paths, axis=0)  # (5, K_total, 3)
actions = np.array(all_actions)
segment_actions = np.array([
    [segment["action"] for segment in path_segments]
    for path_segments in all_segment_actions
], dtype=np.float64)
segment_quadratic_actions = np.array([
    [segment["quadratic_action"] for segment in path_segments]
    for path_segments in all_segment_actions
], dtype=np.float64)
segment_divergence_actions = np.array([
    [segment["divergence_action"] for segment in path_segments]
    for path_segments in all_segment_actions
], dtype=np.float64)

np.savez(SIM_DIR / "least_action_paths_ot_global.npz",
         paths=paths, 
         actions=actions,
         segment_actions=segment_actions,
         segment_quadratic_actions=segment_quadratic_actions,
         segment_divergence_actions=segment_divergence_actions,
         path_sequences=np.array(all_path_sequences),
         path_labels=np.array(all_path_labels),
         all_basins=np.array([[b['x'], b['y'], b['z'], b['U']] for b in global_basins]), 
         valid_indices=valid_indices)
print(f"\nSaved: {SIM_DIR / 'least_action_paths_ot_global.npz'}")

# PLACEHOLDER_VIS


# ========== Visualization ==========

print("\nPlotting complete least-action paths through global basins...")

path_colors = ['#E63946', '#2A9D8F', '#264653', '#F4A261', '#6A0DAD']
basin_colors = [
    '#E63946',  # G1 - red
    '#2A9D8F',  # G2 - teal
    '#E9C46A',  # G3 - gold
    '#264653',  # G4 - dark blue
    '#F4A261',  # G5 - orange
    '#6A0DAD',  # G6 - purple
    '#1D4ED8',  # G7 - blue
    '#059669',  # G8 - green
]

# Each triplet defines one 2D slice through the 3D basin coordinates.  The
# corresponding path starts at the first basin, passes through the second,
# and reaches the third before continuing to G6.
basin_triplets = [
    ([3, 0, 7], "G4-G1-G8"),
    ([3, 1, 7], "G4-G2-G8"),
    ([3, 2, 7], "G4-G3-G8"),
    ([3, 4, 7], "G4-G5-G8"),
    ([3, 6, 7], "G4-G7-G8"),
]


def plane_projection_basis(basin_indices, global_basins):
    """Return an origin and orthonormal in-plane basis from three basins."""
    points = np.array(
        [
            [
                global_basins[i]['x'],
                global_basins[i]['y'],
                global_basins[i]['z'],
            ]
            for i in basin_indices
        ],
        dtype=np.float64,
    )
    origin = points[0]
    u = points[1] - origin
    u_norm = np.linalg.norm(u)
    normal = np.cross(u, points[2] - origin)
    normal_norm = np.linalg.norm(normal)

    if u_norm == 0.0 or normal_norm == 0.0:
        labels = ', '.join(f'G{i + 1}' for i in basin_indices)
        raise ValueError(f'Cannot define a plane from collinear basins: {labels}.')

    u = u / u_norm
    normal = normal / normal_norm
    v = np.cross(normal, u)
    return origin, u, v


def project_onto_plane(points, origin, u, v):
    """Orthogonally project 3D points into coordinates of a slice plane."""
    offsets = np.asarray(points, dtype=np.float64) - origin
    return np.column_stack((offsets @ u, offsets @ v))


print("Plotting orthogonal projections onto basin-defined 2D slices...")
fig, axes = plt.subplots(1, len(basin_triplets), figsize=(24, 5.5), squeeze=False)
axes = axes[0]
all_basin_coords = np.array(
    [[b['x'], b['y'], b['z']] for b in global_basins], dtype=np.float64
)

for slice_idx, ((triplet, slice_label), ax) in enumerate(zip(basin_triplets, axes)):
    origin, u, v = plane_projection_basis(triplet, global_basins)
    projected_basins = project_onto_plane(all_basin_coords, origin, u, v)
    projected_path = project_onto_plane(paths[slice_idx], origin, u, v)

    ax.plot(
        projected_path[:, 0],
        projected_path[:, 1],
        color=path_colors[slice_idx],
        linewidth=2.5,
        alpha=0.9,
        zorder=3,
        label=f'Least-action path (S={actions[slice_idx]:.3f})',
    )
    ax.scatter(
        projected_path[0, 0], projected_path[0, 1],
        color=path_colors[slice_idx], s=42, zorder=4,
    )
    ax.scatter(
        projected_path[-1, 0], projected_path[-1, 1],
        color=path_colors[slice_idx], s=48, marker='>', zorder=4,
    )

    for basin_idx in valid_indices:
        selected = basin_idx in triplet
        ax.scatter(
            projected_basins[basin_idx, 0],
            projected_basins[basin_idx, 1],
            color=basin_colors[basin_idx],
            s=105 if selected else 55,
            edgecolors='black' if selected else 'white',
            linewidths=1.2 if selected else 0.7,
            alpha=1.0 if selected else 0.7,
            zorder=5 if selected else 2,
        )
        ax.annotate(
            f'G{basin_idx + 1}',
            (projected_basins[basin_idx, 0], projected_basins[basin_idx, 1]),
            xytext=(4, 4),
            textcoords='offset points',
            fontsize=8,
            color=basin_colors[basin_idx],
            fontweight='bold' if selected else 'normal',
        )

    displayed = np.vstack((projected_basins[valid_indices], projected_path))
    lower = displayed.min(axis=0)
    upper = displayed.max(axis=0)
    center = 0.5 * (lower + upper)
    half_width = max((upper - lower).max() * 0.58, 0.5)
    ax.set_xlim(center[0] - half_width, center[0] + half_width)
    ax.set_ylim(center[1] - half_width, center[1] + half_width)
    ax.set_aspect('equal', adjustable='box')
    ax.axhline(0.0, color='#9CA3AF', linewidth=0.7, zorder=0)
    ax.axvline(0.0, color='#9CA3AF', linewidth=0.7, zorder=0)
    ax.grid(alpha=0.2)
    ax.set_title(slice_label, fontsize=11)
    ax.set_xlabel('Plane coordinate $u$')
    if slice_idx == 0:
        ax.set_ylabel('Plane coordinate $v$')

fig.suptitle('Least-Action Paths Projected onto Basin-Defined 2D Slices', y=1.02)
fig.tight_layout()
fig.savefig(
    SIM_DIR / 'basins_least_action_paths_ot_global_slices.png',
    dpi=300,
    bbox_inches='tight',
)
fig.savefig(
    SIM_DIR / 'basins_least_action_paths_ot_global_slices.svg',
    dpi=300,
    bbox_inches='tight',
)
plt.close(fig)
print(f"Saved: {SIM_DIR / 'basins_least_action_paths_ot_global_slices.png'}")
print(f"Saved: {SIM_DIR / 'basins_least_action_paths_ot_global_slices.svg'}")

fig = plt.figure(figsize=(14, 12))
ax = fig.add_subplot(111, projection='3d')

# Data embeddings
scatter = ax.scatter(
    embedding[:, 0], embedding[:, 1], embedding[:, 2],
    c=time_numeric, cmap="Spectral", s=5, alpha=0.4, depthshade=True,
    vmin=time_min, vmax=time_max, edgecolors="none",
)
cbar = plt.colorbar(scatter, shrink=0.3)
cbar.set_ticks(unique_times)
cbar.set_label("Time")

# Plot paths
for pi in range(5):
    ax.plot(paths[pi, :, 0], paths[pi, :, 1], paths[pi, :, 2],
            color=path_colors[pi], linewidth=2.5, alpha=0.85)
    # Arrow at midpoint
    mid_idx = K_total // 2
    dx = paths[pi, mid_idx+1, 0] - paths[pi, mid_idx-1, 0]
    dy = paths[pi, mid_idx+1, 1] - paths[pi, mid_idx-1, 1]
    dz = paths[pi, mid_idx+1, 2] - paths[pi, mid_idx-1, 2]
    ax.quiver(paths[pi, mid_idx, 0], paths[pi, mid_idx, 1], paths[pi, mid_idx, 2],
              dx, dy, dz, color=path_colors[pi], arrow_length_ratio=0.4,
              linewidth=2, alpha=0.9)

# Plot all valid basins with distinct colors and labels
for i in valid_indices:
    b = global_basins[i]
    marker = 'o'
    size = 150
    ax.scatter(b['x'], b['y'], b['z'], c=basin_colors[i], s=size, marker=marker,
               edgecolors='black', linewidths=1.5, zorder=10)
    ax.text(b['x'] + 0.08, b['y'] + 0.08, b['z'] + 0.08,
            f"G{i+1}\nU={b['U']:.2f}", fontsize=8, fontweight='bold',
            color=basin_colors[i], zorder=11)

# Legend
legend_elements = []
for pi in range(5):
    legend_elements.append(
        Line2D([0], [0], color=path_colors[pi], lw=2.5,
               label=f"{path_labels[pi]} (S={actions[pi]:.4f})"))
legend_elements.append(Line2D([0], [0], lw=0, label=""))
for i in valid_indices:
    b = global_basins[i]
    legend_elements.append(
        Line2D([0], [0], marker='o', color=basin_colors[i], lw=0,
               markersize=10, markeredgecolor='black', markeredgewidth=0.8,
               label=f"G{i+1}: U={b['U']:.3f}"))

ax.legend(handles=legend_elements, loc="upper right", fontsize=8, ncol=1)
ax.view_init(elev=ELEV, azim=AZIM, roll=0)
ax.set_axis_off()
ax.set_title("Complete Least-Action Paths: G4 → (G1/G2/G3/G5/G7) → G8 → G6", fontsize=13)
plt.tight_layout()
plt.savefig(SIM_DIR / "basins_least_action_paths_ot_global.png", dpi=300, bbox_inches="tight")
plt.savefig(SIM_DIR / "basins_least_action_paths_ot_global.svg", transparent=True,
            dpi=300, bbox_inches="tight")
plt.close()
print(f"Saved: {SIM_DIR / 'basins_least_action_paths_ot_global.png'}")
print(f"Saved: {SIM_DIR / 'basins_least_action_paths_ot_global.svg'}")

# ========== Summary ==========

print(f"\n{'='*60}")
print("Complete Least-Action Paths Summary:")
print(f"  All paths: G4 → intermediate → G8 → G6")
print(f"  Points per path: {K_total} ({n_segments} segments x {K_seg-1} + 1)")
print()
for pi in range(5):
    print(f"  Path {pi+1} ({path_labels[pi]}): action = {actions[pi]:.6f}")
print(f"\n  Lowest action: Path {np.argmin(actions)+1} ({all_path_labels[np.argmin(actions)]})")
print(f"  Highest action: Path {np.argmax(actions)+1} ({all_path_labels[np.argmax(actions)]})")
print(f"{'='*60}")
