#!/usr/bin/env python3
"""
Compute 3D UMAP embeddings from FGW, GW contour, and feature Euclidean distances.
Plot all three side by side for comparison, colored by time.
"""

import numpy as np
import anndata
import umap
import numba
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

DATA_PATH = Path("/root/autodl-tmp/data/cell_data_FGW.h5ad")
OUT_DIR = Path("/root/autodl-tmp/data")

ELEV = 20
AZIM = 243

@numba.njit(parallel=True)
def fast_knn_indices(X, n_neighbors):
    knn_indices = np.empty((X.shape[0], n_neighbors), dtype=np.int32)
    for row in numba.prange(X.shape[0]):
        v = X[row].argsort(kind="quicksort")
        v = v[:n_neighbors]
        knn_indices[row] = v
    return knn_indices


def compute_umap_from_distance(D, n_neighbors=15, min_dist=0.5):
    """Compute 3D UMAP from a precomputed distance matrix (matches compute_embedding.py)."""
    D = np.nan_to_num(D, copy=False, nan=0.0)
    knn_indices = fast_knn_indices(D, n_neighbors)
    knn_dists = D[np.arange(D.shape[0])[:, None], knn_indices].copy()
    knn_dists[knn_dists == np.inf] = 0

    um = umap.UMAP(
        precomputed_knn=(knn_indices, knn_dists, None),
        n_neighbors=n_neighbors,
        n_components=3,
        min_dist=min_dist,
        densmap=False,
    )
    embedding = um.fit_transform(D)
    embedding = np.mean(embedding, axis=0) - embedding
    embedding = (embedding - embedding.mean(axis=0)) / embedding.std(axis=0)
    return embedding


# ========== Load data ==========

print("Loading data...")
adata = anndata.read_h5ad(DATA_PATH)
time_obs = adata.obs["time"]
time_numeric = time_obs.astype(str).astype(float) if time_obs.dtype.name == 'category' else time_obs
unique_times = sorted(time_numeric.unique())
print(f"  {adata.n_obs} cells, time points: {unique_times}")

# ========== Compute UMAP for each distance ==========

dist_configs = [
    ("FGW_dist", "Fused GW"),
    ("GW_contour_dist", "Contour GW (sliced)"),
    ("feature_euclidean_dist", "Feature Euclidean"),
]

embeddings = {}

for key, label in dist_configs:
    print(f"\nComputing UMAP for {label} ({key})...")
    D = np.array(adata.obsp[key].todense()).astype(np.float32)
    # Symmetrize (in case of rounding)
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    emb = compute_umap_from_distance(D, n_neighbors=15, min_dist=0.5)
    embeddings[key] = emb
    print(f"  Done. Shape: {emb.shape}")

# ========== Plot comparison ==========

print("\nPlotting comparison...")
fig = plt.figure(figsize=(18, 6))

for idx, (key, label) in enumerate(dist_configs):
    ax = fig.add_subplot(1, 3, idx + 1, projection='3d')
    emb = embeddings[key]

    sc = ax.scatter(
        emb[:, 0], emb[:, 1], emb[:, 2],
        c=time_numeric, cmap='Spectral', s=3, alpha=0.6,
        vmin=time_numeric.min(), vmax=time_numeric.max(),
        edgecolors='none', depthshade=True,
    )
    ax.view_init(elev=ELEV, azim=AZIM)
    ax.set_title(label, fontsize=12)
    ax.set_axis_off()

# Shared colorbar
cbar_ax = fig.add_axes([0.92, 0.25, 0.012, 0.5])
cbar = plt.colorbar(sc, cax=cbar_ax)
cbar.set_ticks(unique_times)
cbar.set_label("Time (h)")

plt.suptitle("3D UMAP Embeddings: FGW vs Contour GW vs Feature Euclidean",
             fontsize=13, y=0.95)
plt.tight_layout(rect=[0, 0, 0.91, 0.93])
out_path = OUT_DIR / "umap_comparison_3distances.png"
plt.savefig(out_path, dpi=200, bbox_inches='tight')
plt.close()
print(f"Saved: {out_path}")

# ========== Also save individual embeddings ==========

for key, label in dist_configs:
    save_path = OUT_DIR / f"umap_3d_{key}.npy"
    np.save(save_path, embeddings[key])
    print(f"Saved: {save_path}")

print("\nDone!")
