#!/usr/bin/env python3
"""
Analyze trajectory pathways: cluster endpoints, identify distinct pathways,
and visualize divergence points.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from pathlib import Path

# ========== Config ==========
SIM_DIR = Path("/root/autodl-tmp/sim")
TRAJ_PATH = SIM_DIR / "trajectories_1M_ot.npz"
EMBEDDING_PATH = Path("/root/autodl-tmp/data/umap_3d_embedding.npy")
DATA_PATH = Path("/root/autodl-tmp/data/cell_data_FGW.h5ad")

# ========== Load data ==========

print("Loading trajectories...")
traj_data = np.load(TRAJ_PATH)
traj = traj_data["trajectories"].astype(np.float32)  # (500, 1000000, 3)
n_steps, n_traj, n_dim = traj.shape
print(f"  Trajectories shape: {traj.shape}")

print("Loading embedding and time labels...")
embedding = np.load(EMBEDDING_PATH)

import anndata
adata = anndata.read_h5ad(DATA_PATH)
time_obs = adata.obs["time"]
time_numeric = time_obs.astype(str).astype(float) if time_obs.dtype.name == "category" else time_obs
unique_times = sorted(time_numeric.unique())

# ========== Cluster endpoints ==========

endpoints = traj[-1, :, :]  # (N, 3)
midpoints = traj[n_steps // 2, :, :]  # (N, 3)

# For large N, use a subsample for silhouette scoring (full data for KMeans)
MAX_SIL_SAMPLE = 50000
print(f"\nClustering {n_traj:,} endpoints...")

print("Finding optimal number of clusters (silhouette score)...")
sil_scores = {}
rng = np.random.default_rng(42)
sil_idx = rng.choice(n_traj, size=min(MAX_SIL_SAMPLE, n_traj), replace=False)

for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels_all = km.fit_predict(endpoints)
    sil = silhouette_score(endpoints[sil_idx], labels_all[sil_idx])
    sil_scores[k] = sil
    print(f"  k={k}: silhouette={sil:.3f}")

best_k = max(sil_scores, key=sil_scores.get)
print(f"\nBest k={best_k} (silhouette={sil_scores[best_k]:.3f})")

km_final = KMeans(n_clusters=best_k, n_init=10, random_state=42)
labels = km_final.fit_predict(endpoints)

# ========== Pathway visualization ==========

N_VIS = 2000  # trajectories to plot individually
print(f"\nPlotting pathway clusters (visualizing {N_VIS} trajectories)...")
colors = plt.cm.Set1(np.linspace(0, 1, best_k))

fig = plt.figure(figsize=(18, 6))

# Panel 1: Clustered endpoints in 3D (subsample for visibility)
ax1 = fig.add_subplot(131, projection="3d")
vis_idx = rng.choice(n_traj, size=min(5000, n_traj), replace=False)
for ci in range(best_k):
    mask = labels[vis_idx] == ci
    pts = endpoints[vis_idx][mask]
    ax1.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                c=[colors[ci]], s=10, alpha=0.4, label=f"Pathway {ci+1} (n={np.sum(labels==ci):,})")
ax1.set_title(f"Endpoint Clusters (k={best_k})")
ax1.legend(fontsize=8)
ax1.set_xlabel("UMAP 1"); ax1.set_ylabel("UMAP 2"); ax1.set_zlabel("UMAP 3")

# Panel 2: Trajectories colored by cluster (subsample)
ax2 = fig.add_subplot(132, projection="3d")
vis_per_cluster = N_VIS // best_k
for ci in range(best_k):
    cluster_idx = np.where(labels == ci)[0]
    chosen = rng.choice(cluster_idx, size=min(vis_per_cluster, len(cluster_idx)), replace=False)
    for idx in chosen:
        path = traj[:, idx, :]
        ax2.plot(path[:, 0], path[:, 1], path[:, 2],
                 color=colors[ci], alpha=0.15, linewidth=0.3)
ax2.scatter(embedding[:, 0], embedding[:, 1], embedding[:, 2],
            c="lightgray", s=1, alpha=0.1)
ax2.set_title("Trajectories by Pathway")
ax2.set_xlabel("UMAP 1"); ax2.set_ylabel("UMAP 2"); ax2.set_zlabel("UMAP 3")

# Panel 3: Silhouette scores
ax3 = fig.add_subplot(133)
ks = sorted(sil_scores.keys())
ax3.plot(ks, [sil_scores[k] for k in ks], "o-", color="steelblue", linewidth=2)
ax3.axvline(best_k, color="red", linestyle="--", alpha=0.7, label=f"Best k={best_k}")
ax3.set_xlabel("Number of clusters (k)")
ax3.set_ylabel("Silhouette score")
ax3.set_title("Cluster Quality")
ax3.legend()
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(SIM_DIR / "trajectory_pathways_ot.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"Saved: {SIM_DIR / 'trajectory_pathways_ot.png'}")

# ========== Averaged trajectories + data embeddings ==========

print("\nPlotting averaged trajectories with data embeddings...")
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection="3d")

time_min, time_max = time_numeric.min(), time_numeric.max()
scatter = ax.scatter(
    embedding[:, 0], embedding[:, 1], embedding[:, 2],
    c=time_numeric, cmap="Spectral", s=8, alpha=0.6, depthshade=True,
    vmin=time_min, vmax=time_max, edgecolors="none",
)
cbar = plt.colorbar(scatter, shrink=0.3)
cbar.set_ticks(unique_times)
cbar.set_label("Time")

for ci in range(best_k):
    mask = labels == ci
    avg_path = traj[:, mask, :].mean(axis=1)  # (n_steps, 3)
    ax.plot(avg_path[:, 0], avg_path[:, 1], avg_path[:, 2],
            color=colors[ci], linewidth=3, label=f"Pathway {ci+1} (n={mask.sum()})")

ax.set_xlabel("UMAP 1", fontsize=12)
ax.set_ylabel("UMAP 2", fontsize=12)
ax.set_zlabel("UMAP 3", fontsize=12)
ax.set_title("Averaged Pathway Trajectories + Observed Cells", fontsize=13)
ax.legend(loc="upper right", fontsize=10)
ax.view_init(elev=20, azim=243, roll=0)
ax.set_axis_off()
plt.tight_layout()
plt.savefig(SIM_DIR / "pathway_averages_ot.png", dpi=300, bbox_inches="tight")
plt.savefig(SIM_DIR / "pathway_averages_ot.svg", transparent=True, dpi=300, bbox_inches="tight")
plt.close()
print(f"Saved: {SIM_DIR / 'pathway_averages_ot.png'}")
print(f"Saved: {SIM_DIR / 'pathway_averages_ot.svg'}")

# ========== Divergence analysis ==========

print("\nAnalyzing pathway divergence over time...")
time_fracs = np.linspace(0, 1, n_steps)
centroids_over_time = np.zeros((n_steps, best_k, n_dim))

for ci in range(best_k):
    mask = labels == ci
    centroids_over_time[:, ci, :] = traj[:, mask, :].mean(axis=1)

# Pairwise distances between pathway centroids over time
n_pairs = best_k * (best_k - 1) // 2
pair_dists = np.zeros((n_steps, n_pairs))
pair_labels = []
pi = 0
for ci in range(best_k):
    for cj in range(ci + 1, best_k):
        pair_dists[:, pi] = np.linalg.norm(
            centroids_over_time[:, ci, :] - centroids_over_time[:, cj, :], axis=1
        )
        pair_labels.append(f"P{ci+1} vs P{cj+1}")
        pi += 1

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Panel 1: Inter-pathway distances over time
ax = axes[0]
for pi in range(n_pairs):
    ax.plot(time_fracs * 4.0, pair_dists[:, pi], linewidth=2, label=pair_labels[pi])
ax.set_xlabel("Simulation time")
ax.set_ylabel("Distance between pathway centroids")
ax.set_title("Pathway Divergence Over Time")
ax.legend()
ax.grid(True, alpha=0.3)
ax.axhline(0, color="gray", linewidth=0.5)

# Mark approximate divergence point (where distance exceeds 20% of final)
for pi in range(n_pairs):
    final_dist = pair_dists[-1, pi]
    threshold = 0.2 * final_dist
    diverge_idx = np.argmax(pair_dists[:, pi] > threshold)
    diverge_time = time_fracs[diverge_idx] * 4.0
    ax.axvline(diverge_time, color=f"C{pi}", linestyle=":", alpha=0.5)

# Panel 2: Intra-pathway spread over time (subsample timesteps for speed)
ax = axes[1]
step = max(1, n_steps // 100)
t_indices = np.arange(0, n_steps, step)
for ci in range(best_k):
    mask = labels == ci
    spread = np.zeros(len(t_indices))
    for ti, t_idx in enumerate(t_indices):
        pts = traj[t_idx, mask, :]
        spread[ti] = np.std(np.linalg.norm(pts - pts.mean(axis=0), axis=1))
    ax.plot(time_fracs[t_indices] * 4.0, spread, linewidth=2, label=f"Pathway {ci+1}", color=colors[ci])
ax.set_xlabel("Simulation time")
ax.set_ylabel("Intra-pathway spread (std of distances)")
ax.set_title("Pathway Coherence Over Time")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(SIM_DIR / "pathway_divergence_ot.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"Saved: {SIM_DIR / 'pathway_divergence_ot.png'}")

# ========== Summary stats ==========

print(f"\n{'='*60}")
print("Pathway Analysis Summary:")
print(f"  Total trajectories: {n_traj:,}")
print(f"  Number of pathways: {best_k}")
print(f"  Silhouette score: {sil_scores[best_k]:.3f}")
for ci in range(best_k):
    mask = labels == ci
    centroid = endpoints[mask].mean(axis=0)
    print(f"  Pathway {ci+1}: n={mask.sum():,}, "
          f"endpoint centroid=({centroid[0]:+.2f}, {centroid[1]:+.2f}, {centroid[2]:+.2f})")
print(f"{'='*60}")
