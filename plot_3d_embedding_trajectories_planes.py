#!/usr/bin/env python3
"""
3D visualization of the morphology landscape, one slice plane per figure:
  - UMAP embedding (data points)
  - 1000 example trajectories
  - One slice plane (gray, translucent) per figure
View angle matches trajectories_align.py (elev=20, azim=243).
Outputs SVG with transparent background at 300 DPI, no axis decorations.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from pathlib import Path

# ========== Config ==========
SIM_DIR = Path("/root/autodl-tmp/morphology/sim")
DATA_DIR = Path("/root/autodl-tmp/morphology/data")

PATHS_FILE = SIM_DIR / "least_action_paths_ot_global.npz"
TRAJ_FILE = SIM_DIR / "trajectories_1k_ot.npz"
TRAJ_1M_FILE = SIM_DIR / "trajectories_1M_ot.npz"
EMBEDDING_PATH = DATA_DIR / "umap_3d_embedding.npy"

N_TRAJ = 1000
RANDOM_SEED = 0
PLANE_PAD = 0.5

# View matches trajectories_align.py:156
VIEW_ELEV = 20
VIEW_AZIM = 243
VIEW_ROLL = 0

sequences = [
    ([3, 0, 7, 5], "G4-G1-G8-G6"),
    ([3, 1, 7, 5], "G4-G2-G8-G6"),
    ([3, 2, 7, 5], "G4-G3-G8-G6"),
    ([3, 4, 7, 5], "G4-G5-G8-G6"),
    ([3, 6, 7, 5], "G4-G7-G8-G6"),
]

star_colors = ['#E63946', '#2A9D8F', '#264653', '#F4A261', '#6A0DAD']


# ========== Helpers ==========

def fit_plane_from_points(pts_3d):
    center = pts_3d.mean(axis=0)
    centered = pts_3d - center
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    return center, Vt[0], Vt[1], Vt[2]


def project_to_plane(points, center, e1, e2):
    centered = points - center
    return centered @ e1, centered @ e2


def plane_quad(center, e1, e2, u_range, v_range):
    u0, u1 = u_range
    v0, v1 = v_range
    corners_uv = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    return np.array([center + u * e1 + v * e2 for u, v in corners_uv])


def strip_axis(ax):
    """Remove 3D axis frame, panes, grids, ticks, and labels."""
    ax.set_axis_off()
    ax.grid(False)
    ax.xaxis.pane.set_visible(False)
    ax.yaxis.pane.set_visible(False)
    ax.zaxis.pane.set_visible(False)
    ax.xaxis.line.set_visible(False)
    ax.yaxis.line.set_visible(False)
    ax.zaxis.line.set_visible(False)


# ========== Load data ==========
print("Loading data...")
paths_data = np.load(PATHS_FILE, allow_pickle=True)
all_basins = paths_data['all_basins']

embedding = np.load(EMBEDDING_PATH)

if TRAJ_FILE.exists():
    traj_npz = np.load(TRAJ_FILE)
    trajectories = traj_npz['trajectories']
    print(f"  Loaded {TRAJ_FILE.name}: shape={trajectories.shape}")
else:
    traj_npz = np.load(TRAJ_1M_FILE, mmap_mode='r')
    trajectories = traj_npz['trajectories']
    print(f"  Loaded {TRAJ_1M_FILE.name}: shape={trajectories.shape}")

T_steps, N_have, _ = trajectories.shape
rng = np.random.RandomState(RANDOM_SEED)
if N_have >= N_TRAJ:
    sel = rng.choice(N_have, N_TRAJ, replace=False)
    traj_sample = np.asarray(trajectories[:, sel, :], dtype=np.float32)
else:
    traj_sample = np.asarray(trajectories, dtype=np.float32)
print(f"  Trajectory sample: {traj_sample.shape}")
print(f"  Embedding: {embedding.shape}")


# ========== Plot one figure per slice plane ==========
print("\nRendering one figure per slice plane...")
for ti, (seq_idx, label) in enumerate(sequences):
    # Map sequence label to basin correspondence string for the title
    basin_names = [f"G{idx+1}" for idx in seq_idx]
    title = f"Slice plane through basins: {' - '.join(basin_names)}"

    pts_3d = np.array([[all_basins[i, 0], all_basins[i, 1], all_basins[i, 2]]
                       for i in seq_idx])
    center, e1, e2, normal = fit_plane_from_points(pts_3d)

    # Bound the quad by data points near the plane (keeps quad compact)
    emb_u, emb_v = project_to_plane(embedding, center, e1, e2)
    emb_centered = embedding - center
    dist_to_plane = np.abs(emb_centered @ normal)
    near = dist_to_plane < 1.0
    if near.sum() < 50:
        near = np.ones(len(embedding), dtype=bool)
    u_near, v_near = emb_u[near], emb_v[near]
    u_range = (u_near.min() - PLANE_PAD, u_near.max() + PLANE_PAD)
    v_range = (v_near.min() - PLANE_PAD, v_near.max() + PLANE_PAD)
    quad = plane_quad(center, e1, e2, u_range, v_range)

    # Render
    fig = plt.figure(figsize=(10, 9))
    ax = fig.add_subplot(111, projection='3d')
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    strip_axis(ax)

    # Embedding points
    ax.scatter(embedding[:, 0], embedding[:, 1], embedding[:, 2],
               s=3, c='black', alpha=0.25, rasterized=True,
               depthshade=False)

    # 1000 trajectories
    for n in range(traj_sample.shape[1]):
        ax.plot(traj_sample[:, n, 0], traj_sample[:, n, 1], traj_sample[:, n, 2],
                color='#1f77b4', alpha=0.04, lw=0.3, rasterized=True)

    # The single slice plane
    poly = Poly3DCollection([quad], alpha=0.22,
                            facecolor='gray', edgecolor='dimgray',
                            linewidths=1.2)
    ax.add_collection3d(poly)

    # Basin star markers for this sequence
    for gi, idx in enumerate(seq_idx):
        p = all_basins[idx]
        ax.scatter(p[0], p[1], p[2], s=220, c=star_colors[ti],
                   marker='*', edgecolors='black', linewidths=1.2,
                   depthshade=False, zorder=10)
        ax.text(p[0] + 0.05, p[1] + 0.05, p[2] + 0.08,
                f'G{idx+1}', fontsize=11, fontweight='bold', color='black')

    ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM, roll=VIEW_ROLL)
    ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
    plt.tight_layout()

    out_path = SIM_DIR / f"slice_plane_3d_{label.replace('-', '_')}.svg"
    plt.savefig(out_path, dpi=300, bbox_inches='tight', transparent=True,
                format='svg')
    plt.close(fig)
    print(f"  [{ti+1}/{len(sequences)}] {label}: {out_path.name}")

print("\nDone!")
