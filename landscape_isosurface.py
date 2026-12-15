#!/usr/bin/env python3
"""
Visualize landscape isosurfaces at multiple energy levels.
Uses the OT-trained landscape U grid and matches the view angle from trajectories_align.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
from skimage.measure import marching_cubes

# ========== Config ==========
SIM_DIR = Path("/root/autodl-tmp/sim")
U_PATH = SIM_DIR / "U_grid_3d_ot.npz"

ELEV = 20
AZIM = 243

# Nature-style colormap
nature_colors = [
    '#1E3A8A', '#1D4ED8', '#2563EB', '#0891B2', '#059669',
    '#65A30D', '#EAB308', '#F59E0B', '#EF4444', '#DC2626', '#991B1B',
]
nature_cmap = LinearSegmentedColormap.from_list('Nature', nature_colors, N=256)

# ========== Load U grid ==========

print("Loading U grid...")
data = np.load(U_PATH)
Ugrid = data['U']
x = data['xcent']
y = data['ycent']
z = data['zcent']

finite = np.isfinite(Ugrid)
U_clean = np.where(finite, Ugrid, np.nanmax(Ugrid[finite]))

vmin = float(np.nanmin(U_clean)) + 1.5
vmax = float(np.quantile(U_clean[finite], 0.55))
levels = np.linspace(vmin, vmax, 16)
print(f"  U range for isosurfaces: {vmin:.4f} to {vmax:.4f}")

spacing = (x[1] - x[0], y[1] - y[0], z[1] - z[0])


# ========== Helper ==========

def extract_isosurface(U_grid, level):
    try:
        verts, faces, _, _ = marching_cubes(U_grid, level=level, spacing=spacing)
        px = x[0] + verts[:, 0]
        py = y[0] + verts[:, 1]
        pz = z[0] + verts[:, 2]
        return px, py, pz, faces
    except Exception:
        return None, None, None, None


# ========== Individual isosurface panels ==========

norm = plt.Normalize(vmin=vmin, vmax=vmax)
n_show = 10
show_levels = levels[np.linspace(0, len(levels) - 2, n_show, dtype=int)]

print(f"\nRendering {n_show} individual isosurface panels...")
for level in show_levels:
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    px, py, pz, faces = extract_isosurface(U_clean, level)
    if px is not None:
        ax.plot_trisurf(px, py, pz, triangles=faces,
                        color=nature_cmap(norm(level)), alpha=0.75,
                        linewidth=0.0, edgecolor='none', antialiased=True)
    ax.view_init(elev=ELEV, azim=AZIM, roll=0)
    ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(SIM_DIR / f"landscape_isosurface_level{level:.2f}.svg",
                transparent=True, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Level {level:.2f} saved")

