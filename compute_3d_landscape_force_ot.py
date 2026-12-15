#!/usr/bin/env python3
"""
Compute landscape (U = -log p) and force field (F = flow + score) on a 3D grid
using pre-simulated trajectories from simulate_1M_trajectories_ot.py.

Reads: sim/trajectories_1M_ot.npz
Outputs: sim/U_grid_3d_ot.npz, sim/F_grid_3d_ot.npz, plots
"""

import numpy as np
import torch
import torch.nn as nn
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

# ========== Config ==========
MODEL_PATH = Path("/root/autodl-tmp/train/force_field_model_ot.pt")
TRAJ_PATH = Path("/root/autodl-tmp/sim/trajectories_1M_ot.npz")
EMBEDDING_PATH = Path("/root/autodl-tmp/data/umap_3d_embedding.npy")
OUT_DIR = Path("/root/autodl-tmp/sim")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SIGMA = 0.25
TIME_HORIZON = 4.0

BINS = 100
EPS = 1e-15
QUIVER_STEP = 4
MAX_SCATTER_POINTS = 200000

use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")
print(f"Using device: {device}")

# ========== MLP ==========

class MLP(nn.Module):
    def __init__(self, dim, time_varying=True, w=64):
        super().__init__()
        input_dim = dim + 1 if time_varying else dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, w), nn.SiLU(),
            nn.Linear(w, w), nn.SiLU(),
            nn.Linear(w, w), nn.SiLU(),
            nn.Linear(w, dim),
        )

    def forward(self, x):
        return self.net(x)

# ========== Load model ==========

print("Loading OT-trained model...")
ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
dim = ckpt["model_config"]["dim"]

def strip_compiled_prefix(state_dict):
    return {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}

flow_sd = strip_compiled_prefix(ckpt["flow_model_state_dict"])
w = flow_sd["net.0.weight"].shape[0]

flow = MLP(dim=dim, time_varying=True, w=w).to(device)
score = MLP(dim=dim, time_varying=True, w=w).to(device)
flow.load_state_dict(flow_sd)
score.load_state_dict(strip_compiled_prefix(ckpt["score_model_state_dict"]))
flow.eval()
score.eval()
print(f"  Model loaded (dim={dim}, width={w})")

# ========== Load pre-simulated trajectories ==========

print(f"\nLoading trajectories from {TRAJ_PATH}...")
traj_data = np.load(TRAJ_PATH)
traj = traj_data["trajectories"]  # (N_TIMESTEPS, N_TRAJ, 3), float16
N_TIMESTEPS, N_TRAJ, _ = traj.shape
print(f"  Shape: {traj.shape}, dtype: {traj.dtype}")
print(f"  {N_TRAJ:,} trajectories, {N_TIMESTEPS} timesteps")

# ========== Compute histogram from trajectories ==========

print("\nComputing 3D histogram from trajectory points...")
embedding = np.load(EMBEDDING_PATH)

# Bin edges from embedding range + margin
xmin, xmax = embedding[:, 0].min(), embedding[:, 0].max()
ymin, ymax = embedding[:, 1].min(), embedding[:, 1].max()
zmin, zmax = embedding[:, 2].min(), embedding[:, 2].max()
margin_x = (xmax - xmin) * 0.1
margin_y = (ymax - ymin) * 0.1
margin_z = (zmax - zmin) * 0.1
xedges = np.linspace(xmin - margin_x, xmax + margin_x, BINS + 1)
yedges = np.linspace(ymin - margin_y, ymax + margin_y, BINS + 1)
zedges = np.linspace(zmin - margin_z, zmax + margin_z, BINS + 1)

# Accumulate histogram in chunks to avoid loading all points at once
H_total = np.zeros((BINS, BINS, BINS), dtype=np.float64)
CHUNK_STEPS = 50  # process 50 timesteps at a time

t_start = time.time()
for t_start_idx in tqdm(range(0, N_TIMESTEPS, CHUNK_STEPS), desc="Histogramming"):
    t_end_idx = min(t_start_idx + CHUNK_STEPS, N_TIMESTEPS)
    pts = traj[t_start_idx:t_end_idx, :, :].astype(np.float32).reshape(-1, 3)
    H_chunk, _ = np.histogramdd(pts, bins=(xedges, yedges, zedges))
    H_total += H_chunk
    del pts

elapsed_hist = time.time() - t_start
print(f"Histogram computed in {elapsed_hist:.1f}s")
print(f"  Total points binned: {int(H_total.sum()):,}")

del traj, traj_data

# ========== Compute landscape U = -log(p) ==========

print("\nComputing landscape U = -log(p)...")
pss = H_total / np.sum(H_total)
U = -np.log(pss + EPS)

xcent = 0.5 * (xedges[:-1] + xedges[1:])
ycent = 0.5 * (yedges[:-1] + yedges[1:])
zcent = 0.5 * (zedges[:-1] + zedges[1:])
Xc, Yc, Zc = np.meshgrid(xcent, ycent, zcent, indexing='ij')

np.savez_compressed(OUT_DIR / "U_grid_3d_ot.npz",
                     U=U.astype(np.float32),
                     xcent=xcent, ycent=ycent, zcent=zcent,
                     xedges=xedges, yedges=yedges, zedges=zedges)
print(f"Saved U grid: {OUT_DIR / 'U_grid_3d_ot.npz'}")

# ========== Evaluate force field on grid ==========

print("\nEvaluating force field F = flow + score on grid...")
grid_pts = np.stack([Xc.ravel(), Yc.ravel(), Zc.ravel()], axis=1)
grid_bs = 200000
F_all = np.empty_like(grid_pts, dtype=np.float32)

with torch.no_grad():
    for i in tqdm(range(0, grid_pts.shape[0], grid_bs)):
        j = min(i + grid_bs, grid_pts.shape[0])
        p = torch.from_numpy(grid_pts[i:j]).float().to(device)
        t = torch.full((p.shape[0], 1), TIME_HORIZON, device=device)
        inp = torch.cat([p, t], dim=1)
        f = (flow(inp) + score(inp)).detach().cpu().numpy().astype(np.float32)
        F_all[i:j] = f

Fx = F_all[:, 0].reshape(BINS, BINS, BINS)
Fy = F_all[:, 1].reshape(BINS, BINS, BINS)
Fz = F_all[:, 2].reshape(BINS, BINS, BINS)

np.savez_compressed(OUT_DIR / "F_grid_3d_ot.npz",
                     Fx=Fx, Fy=Fy, Fz=Fz,
                     xcent=xcent, ycent=ycent, zcent=zcent)
print(f"Saved F grid: {OUT_DIR / 'F_grid_3d_ot.npz'}")

# ========== Plot: 3D landscape ==========

print("\nPlotting 3D landscape...")
# Reconstruct trajectory-like scatter from histogram for visualization
# Use the histogram to sample points proportionally
rng = np.random.default_rng(42)
n_vis = min(MAX_SCATTER_POINTS, N_TRAJ)

# Sample bin indices weighted by count
flat_H = H_total.ravel()
flat_H = np.maximum(flat_H, 0)
bin_indices = rng.choice(len(flat_H), size=n_vis, p=flat_H / flat_H.sum(), replace=True)
bin_ix, bin_iy, bin_iz = np.unravel_index(bin_indices, (BINS, BINS, BINS))

# Place points uniformly within each bin
sp_x = xedges[bin_ix] + rng.random(n_vis) * (xedges[1] - xedges[0])
sp_y = yedges[bin_iy] + rng.random(n_vis) * (yedges[1] - yedges[0])
sp_z = zedges[bin_iz] + rng.random(n_vis) * (zedges[1] - zedges[0])

uc = U[bin_ix, bin_iy, bin_iz]

fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')
sc = ax.scatter(sp_x, sp_y, sp_z, c=uc, cmap='jet', s=1, alpha=0.25)
plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.1, label='U = -log(p)')
ax.set_title('3D Landscape U (OT-trained model)')
ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
plt.tight_layout()
plt.savefig(OUT_DIR / "U_landscape_3d_ot.png", dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {OUT_DIR / 'U_landscape_3d_ot.png'}")

# ========== Plot: 3D force field ==========

print("Plotting 3D force field...")
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

# Background: landscape scatter (lighter)
ax.scatter(sp_x, sp_y, sp_z, c='lightgray', s=0.5, alpha=0.08)

xs = Xc[::QUIVER_STEP, ::QUIVER_STEP, ::QUIVER_STEP]
ys = Yc[::QUIVER_STEP, ::QUIVER_STEP, ::QUIVER_STEP]
zs = Zc[::QUIVER_STEP, ::QUIVER_STEP, ::QUIVER_STEP]
ux = Fx[::QUIVER_STEP, ::QUIVER_STEP, ::QUIVER_STEP]
uy = Fy[::QUIVER_STEP, ::QUIVER_STEP, ::QUIVER_STEP]
uz = Fz[::QUIVER_STEP, ::QUIVER_STEP, ::QUIVER_STEP]

ax.quiver(xs, ys, zs, ux, uy, uz, length=0.12, normalize=True, linewidth=0.6, alpha=0.8)
ax.set_title('3D Force Field F = flow + score (OT-trained)')
ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
plt.tight_layout()
plt.savefig(OUT_DIR / "vector_field_3d_ot.png", dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {OUT_DIR / 'vector_field_3d_ot.png'}")

# ========== Summary ==========

print("\n" + "=" * 60)
print("Summary:")
print(f"  Loaded {N_TRAJ:,} trajectories from {TRAJ_PATH}")
print(f"  Landscape U: {OUT_DIR / 'U_grid_3d_ot.npz'}")
print(f"  Force field F: {OUT_DIR / 'F_grid_3d_ot.npz'}")
print(f"  Landscape plot: {OUT_DIR / 'U_landscape_3d_ot.png'}")
print(f"  Vector field plot: {OUT_DIR / 'vector_field_3d_ot.png'}")
print("=" * 60)
