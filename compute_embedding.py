#!/usr/bin/env python3
"""
Compute and save the 3D UMAP embedding (standardized) so simulation and plotting
share the exact same coordinate space.
"""

import numpy as np
import anndata
import umap
import numba
from pathlib import Path

DATA_PATH = Path("/root/autodl-tmp/data/cell_data_FGW.h5ad")
SAVE_PATH = Path("/root/autodl-tmp/data/umap_3d_embedding.npy")

@numba.njit(parallel=True)
def fast_knn_indices(X, n_neighbors):
    knn_indices = np.empty((X.shape[0], n_neighbors), dtype=np.int32)
    for row in numba.prange(X.shape[0]):
        v = X[row].argsort(kind="quicksort")
        v = v[:n_neighbors]
        knn_indices[row] = v
    return knn_indices

print("Loading data...")
adata = anndata.read_h5ad(DATA_PATH)
D = np.array(adata.obsp["FGW_dist"].todense())
D = np.nan_to_num(D, copy=False, nan=0.0)
time = adata.obs["time"]

n_neighbors = 15
knn_indices = fast_knn_indices(D, n_neighbors)
knn_dists = D[np.arange(D.shape[0])[:, None], knn_indices].copy()
knn_dists[knn_dists == np.inf] = 0

print("Computing 3D UMAP...")
um = umap.UMAP(
    precomputed_knn=(knn_indices, knn_dists, None),
    n_neighbors=n_neighbors,
    n_components=3,
    min_dist=0.5,
    densmap=False,
)
embedding = um.fit_transform(D)
embedding = np.mean(embedding, axis=0) - embedding
# Standardize (same as training)
embedding = (embedding - embedding.mean(axis=0)) / embedding.std(axis=0)

np.save(SAVE_PATH, embedding)
print(f"Saved embedding ({embedding.shape}) to {SAVE_PATH}")

# Quick sanity check
time_numeric = time.astype(str).astype(float) if time.dtype.name == 'category' else time
for t_val in sorted(time_numeric.unique()):
    mask = time_numeric == t_val
    print(f"  Time {t_val:4.0f}h: n={mask.sum()}, centroid=({embedding[mask].mean(axis=0)[0]:+.3f}, {embedding[mask].mean(axis=0)[1]:+.3f}, {embedding[mask].mean(axis=0)[2]:+.3f})")
