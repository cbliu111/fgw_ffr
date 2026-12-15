"""
Compute distances between cells using three metrics:
1. Contours GW distance: pure Gromov-Wasserstein on cell+nuclei contour geometry
2. Feature Euclidean distance: L2 distance between cell/nuclei feature vectors
3. Fused GW distance: combines contour geometry and features via FGW

Required packages:
pip install ott-jax
pip install scikit-learn
pip install anndata
pip install "jax[cuda12]"
For 10539 cells, the computation time is about 1000 minutes for full FGW.
"""

import time
import jax
import jax.numpy as jnp
import numpy as np
from functools import partial
from ott.geometry import pointcloud
from ott.geometry import geometry
from ott.problems.quadratic import quadratic_problem
from ott.solvers.quadratic import gromov_wasserstein
from ott.solvers.linear import sinkhorn
from sklearn.neighbors import NearestNeighbors
from pathlib import Path

# -----------------------------
# CONFIG
# -----------------------------
FUSED_PENALTY = 0.5
EPS = 1e-2         # entropic regularization (increase for speed)

# -----------------------------
# UTIL: pairwise distances
# -----------------------------
def pairwise_distances(x):
    x2 = jnp.sum(x**2, axis=1, keepdims=True)
    D = x2 + x2.T - 2 * (x @ x.T)
    return jnp.maximum(D, 0.0)

# -----------------------------
# PREPROCESS AnnData -> JAX
# -----------------------------

def preprocess_cells(adata):
    cells = []

    for i in range(adata.n_obs):
        # --- contours ---
        cc = jnp.array(adata.obsm["cell_contour"][i])   # (n, 2)
        nc = jnp.array(adata.obsm["nuclei_contour"][i]) # (n, 2)

        # --- geometry ---
        Cc = pairwise_distances(jnp.array(cc))
        Cn = pairwise_distances(jnp.array(nc))
        C_geom = 0.5 * Cc + 0.5 * Cn

        geom_xx = geometry.Geometry(cost_matrix=C_geom, epsilon=EPS)

        # --- features (broadcast to nodes) ---
        f_cell = jnp.array(adata.obsm["cell_feature"][i])
        f_nuc  = jnp.array(adata.obsm["nuclei_feature"][i])

        f = 0.5 * f_cell + 0.5 * f_nuc  # (d,)

        # broadcast → (n, d)
        f_nodes = jnp.repeat(f[None, :], cc.shape[0], axis=0)

        cells.append((geom_xx, f_nodes))

    return cells

# -----------------------------
# FGW DISTANCE (JIT)
# -----------------------------

@partial(jax.jit, static_argnums=())
def fgw_distance(geom_xx, f_i, geom_yy, f_j):
    ni = f_i.shape[0]
    nj = f_j.shape[0]

    a = jnp.ones(ni) / ni
    b = jnp.ones(nj) / nj

    # proper feature geometry
    geom_xy = pointcloud.PointCloud(f_i, f_j, epsilon=EPS)

    prob = quadratic_problem.QuadraticProblem(
        geom_xx=geom_xx,
        geom_yy=geom_yy,
        geom_xy=geom_xy,
        a=a,
        b=b,
        fused_penalty=FUSED_PENALTY,
    )

    solver = gromov_wasserstein.GromovWasserstein(
        epsilon=EPS,
        linear_solver=sinkhorn.Sinkhorn()
    )
    out = solver(prob)

    return out.reg_gw_cost


# -----------------------------
# PURE GW DISTANCE (contours only, no features)
# -----------------------------

@partial(jax.jit, static_argnums=())
def gw_distance(geom_xx, geom_yy):
    ni = geom_xx.cost_matrix.shape[0]
    nj = geom_yy.cost_matrix.shape[0]

    a = jnp.ones(ni) / ni
    b = jnp.ones(nj) / nj

    prob = quadratic_problem.QuadraticProblem(
        geom_xx=geom_xx,
        geom_yy=geom_yy,
        geom_xy=None,
        a=a,
        b=b,
        fused_penalty=0.0,
    )

    solver = gromov_wasserstein.GromovWasserstein(
        epsilon=EPS,
        linear_solver=sinkhorn.Sinkhorn()
    )
    out = solver(prob)

    return out.reg_gw_cost

# -----------------------------
# FEATURE EUCLIDEAN DISTANCE
# -----------------------------

def compute_feature_euclidean_distance(adata):
    """
    Compute pairwise Euclidean distance between cells based on their
    cell_feature and nuclei_feature vectors.

    Returns: (N, N) distance matrix
    """
    N = adata.n_obs
    features = []

    for i in range(N):
        f_cell = np.array(adata.obsm["cell_feature"][i]).flatten()
        f_nuc = np.array(adata.obsm["nuclei_feature"][i]).flatten()
        features.append(np.concatenate([f_cell, f_nuc]))

    features = np.stack(features, axis=0)  # (N, d_cell + d_nuc)

    # Handle NaN: replace with 0 (missing features treated as zero)
    nan_count = np.isnan(features).sum()
    if nan_count > 0:
        print(f"  WARNING: {nan_count} NaN values in features, replacing with 0")
        features = np.nan_to_num(features, nan=0.0)

    # Pairwise Euclidean distance
    from sklearn.metrics import pairwise_distances as sklearn_pdist
    D = sklearn_pdist(features, metric='euclidean').astype(np.float32)
    return D


# -----------------------------
# CONTOURS GW DISTANCE (sliced approximation)
# -----------------------------

def compute_contours_gw_sliced(adata, n_proj=64):
    """
    Compute pairwise contour GW distance using sliced GW approximation.
    Projects contour point clouds onto random 1D directions, sorts them,
    and computes L2 between sorted projections (= 1D Wasserstein).

    This is orders of magnitude faster than full GW while preserving
    the geometric structure of contours.
    """
    N = adata.n_obs
    print(f"  Computing sliced GW embeddings ({n_proj} projections)...")

    key = jax.random.PRNGKey(42)
    embeddings = []

    for i in range(N):
        cc = jnp.array(adata.obsm["cell_contour"][i])   # (n, 2)
        nc = jnp.array(adata.obsm["nuclei_contour"][i]) # (n, 2)
        # Combine cell and nuclei contours
        combined = jnp.concatenate([cc, nc], axis=0)  # (2n, 2)
        emb = sliced_embedding(combined, n_proj=n_proj, key=key)
        embeddings.append(np.array(emb))

        if (i + 1) % 1000 == 0:
            print(f"    {i+1}/{N} cells embedded", end="\r")

    print(f"    {N}/{N} cells embedded")
    embeddings = np.stack(embeddings, axis=0)  # (N, n_proj * n_points)

    # Handle NaN
    nan_count = np.isnan(embeddings).sum()
    if nan_count > 0:
        print(f"  WARNING: {nan_count} NaN values, replacing with 0")
        embeddings = np.nan_to_num(embeddings, nan=0.0)

    print(f"  Computing pairwise L2 distances on embeddings ({embeddings.shape})...")
    from sklearn.metrics import pairwise_distances as sklearn_pdist
    D = sklearn_pdist(embeddings, metric='euclidean').astype(np.float32)
    print(f"  Done. mean={D.mean():.4f}, max={D.max():.4f}")
    return D


# -----------------------------
# VMAP BATCHING (GPU)
# -----------------------------

def compute_block(cell_i, batch_cells):
    geom_i, f_i = cell_i

    vals = []
    for geom_j, f_j in batch_cells:
        vals.append(fgw_distance(geom_i, f_i, geom_j, f_j))

    return jnp.stack(vals)

def sliced_gw_distance(x, y, n_proj=16, key=jax.random.PRNGKey(0)):
    d = x.shape[1]
    keys = jax.random.split(key, n_proj)

    def one_proj(k):
        v = jax.random.normal(k, (d,))
        v = v / jnp.linalg.norm(v)

        px = jnp.sort(x @ v)
        py = jnp.sort(y @ v)

        # 1D OT (squared L2 between sorted projections)
        return jnp.mean((px - py) ** 2)

    vals = jax.vmap(one_proj)(keys)
    return jnp.mean(vals)

def sliced_embedding(x, n_proj=16, key=jax.random.PRNGKey(0)):
    d = x.shape[1]
    keys = jax.random.split(key, n_proj)

    def proj(k):
        v = jax.random.normal(k, (d,))
        v = v / jnp.linalg.norm(v)
        return jnp.sort(x @ v)

    return jnp.concatenate(jax.vmap(proj)(keys))  # (n_proj * n_points,)

def compute_knn(embeddings, k=100):
    nbrs = NearestNeighbors(n_neighbors=k, algorithm="auto").fit(embeddings)
    _, indices = nbrs.kneighbors(embeddings)
    return indices

# -----------------------------
# FULL MATRIX (BLOCKED)
# -----------------------------
def compute_distance_matrix_batched(cells, batch_size=16):
    N = len(cells)
    cells = [(geom, jnp.array(f)) for geom, f in cells]
    D = np.zeros((N, N), dtype=np.float32)

    total = N * (N + 1) // 2
    done = 0
    start_time = time.time()

    for i in range(N):
        geom_i, f_i = cells[i]

        for j_start in range(i, N, batch_size):
            j_end = min(j_start + batch_size, N)
            batch = cells[j_start:j_end]

            vals = compute_block((geom_i, f_i), batch)
            vals = np.array(vals)

            D[i, j_start:j_end] = vals

            for k, j in enumerate(range(j_start, j_end)):
                D[j, i] = vals[k]

            # progress update
            done += (j_end - j_start)
            elapsed = time.time() - start_time
            rate = done / elapsed if elapsed > 0 else 0
            remaining = (total - done) / rate if rate > 0 else 0

            print(
                f"{done}/{total} "
                f"({done/total:.2%}) | "
                f"ETA: {remaining/60:.1f} min | "
                f"{rate:.1f} pairs/sec",
                end="\r"
            )

    print()  # newline after loop
    return D

def compute_sparse_fgw(cells, knn_indices):
    N = len(cells)
    D = {}

    for i in range(N):
        geom_i, f_i = cells[i]

        for j in knn_indices[i]:
            if j <= i:
                continue

            geom_j, f_j = cells[j]
            d = fgw_distance(geom_i, f_i, geom_j, f_j)

            D[(i, j)] = float(d)
            D[(j, i)] = float(d)

    return D

def prune_topk(D, k=30):
    from collections import defaultdict
    neigh = defaultdict(list)

    for (i, j), d in D.items():
        neigh[i].append((j, d))

    pruned = {}
    for i, lst in neigh.items():
        lst = sorted(lst, key=lambda x: x[1])[:k]
        for j, d in lst:
            pruned[(i, j)] = d

    return pruned

# -----------------------------
# worker
# -----------------------------
def run_fgw_gpu(adata):
    print("Preprocessing...")
    cells = preprocess_cells(adata)

    print("Computing FGW distances on GPU...")
    D = compute_distance_matrix_batched(cells, batch_size=32)

    return D


def run_fgw_pipeline(adata, k=100, k_fgw=30):
    print("Preprocessing...")
    cells = []
    contours = []

    for i in range(adata.n_obs):
        cc = jnp.array(adata.obsm["cell_contour"][i])
        nc = jnp.array(adata.obsm["nuclei_contour"][i])

        Cc = pairwise_distances(cc)
        Cn = pairwise_distances(nc)
        Cc = Cc / (jnp.median(Cc) + 1e-8)
        Cn = Cn / (jnp.median(Cn) + 1e-8)
        C_geom = 0.5 * Cc + 0.5 * Cn

        geom_xx = geometry.Geometry(cost_matrix=C_geom, epsilon=EPS)

        f_cell = jnp.array(adata.obsm["cell_feature"][i])
        f_nuc  = jnp.array(adata.obsm["nuclei_feature"][i])
        f_cell = (f_cell - f_cell.mean()) / (f_cell.std() + 1e-8)
        f_nuc = (f_nuc - f_nuc.mean()) / (f_nuc.std() + 1e-8)
        f = 0.5 * f_cell + 0.5 * f_nuc

        f_nodes = jnp.repeat(f[None, :], cc.shape[0], axis=0)

        cells.append((geom_xx, f_nodes))
        contours.append(cc)  # needed for sliced GW

    print("Building sliced GW embeddings...")

    embeddings = np.stack([np.array(sliced_embedding(cc)) for cc in contours])

    print("Computing kNN (proxy)...")
    from sklearn.neighbors import NearestNeighbors
    nbrs = NearestNeighbors(n_neighbors=k).fit(embeddings)
    _, knn_indices = nbrs.kneighbors(embeddings)

    print("Refining with FGW...")
    from scipy.sparse import lil_matrix
    N = len(cells)
    D = lil_matrix((N, N), dtype=np.float32)

    start_time = time.time()
    for i in range(N):
        geom_i, f_i = cells[i]

        dists = []
        js = []

        for j in knn_indices[i]:
            if j == i:
                continue

            geom_j, f_j = cells[j]
            d = float(fgw_distance(geom_i, f_i, geom_j, f_j))

            dists.append(d)
            js.append(j)

        # keep top-k_fgw neighbors
        idx = np.argsort(dists)[:k_fgw]

        for id_ in idx:
            j = js[id_]
            d = dists[id_]
            D[i, j] = d
            D[j, i] = d

        elapsed = time.time() - start_time
        rate = i / elapsed if elapsed > 0 else 0
        remaining = (N - i) / rate if rate > 0 else 0

        print(
            f"{i}/{N} "
            f"({i / N:.2%}) | "
            f"ETA: {remaining / 60:.1f} min | "
            f"{rate:.1f} pairs/sec",
            end="\r"
        )
        print()  # newline after loop

    return D.tocsr()


if __name__ == "__main__":
    import anndata
    from scipy.sparse import csr_matrix

    DATA_PATH = Path("/root/autodl-tmp/data/cell_data_FGW.h5ad")
    print(f"Loading: {DATA_PATH}")
    adata = anndata.read_h5ad(DATA_PATH)
    print(adata)
    print(f"  Existing obsp keys: {list(adata.obsp.keys())}")

    updated = False

    # --- 1. Feature Euclidean distance ---
    if "feature_euclidean_dist" in adata.obsp:
        print("\n[SKIP] feature_euclidean_dist already exists")
    else:
        print("\n" + "="*60)
        print("Computing feature Euclidean distance...")
        print("="*60)
        D_feat = compute_feature_euclidean_distance(adata)
        print(f"  Shape: {D_feat.shape}, mean={D_feat.mean():.4f}, max={D_feat.max():.4f}")
        adata.obsp["feature_euclidean_dist"] = csr_matrix(D_feat)
        updated = True

    # --- 2. Contours GW distance (sliced approximation) ---
    if "GW_contour_dist" in adata.obsp:
        print("\n[SKIP] GW_contour_dist already exists")
    else:
        print("\n" + "="*60)
        print("Computing contours GW distance (sliced approximation)...")
        print("="*60)
        D_gw = compute_contours_gw_sliced(adata, n_proj=64)
        print(f"  Shape: {D_gw.shape}, mean={D_gw.mean():.4f}, max={D_gw.max():.4f}")
        adata.obsp["GW_contour_dist"] = csr_matrix(D_gw)
        updated = True

    # --- 3. Fused GW distance ---
    if "FGW_dist" in adata.obsp:
        print("\n[SKIP] FGW_dist already exists")
    else:
        print("\n" + "="*60)
        print("Computing Fused GW distance...")
        print("="*60)
        D_fgw = run_fgw_gpu(adata)
        print(f"  Shape: {D_fgw.shape}, mean={D_fgw.mean():.4f}, max={D_fgw.max():.4f}")
        adata.obsp["FGW_dist"] = csr_matrix(D_fgw)
        updated = True

    # --- Save ---
    if updated:
        adata.write_h5ad(DATA_PATH, compression="gzip")
        print(f"\nSaved: {DATA_PATH}")
        print(f"  obsp keys: {list(adata.obsp.keys())}")
    else:
        print("\nAll distances already computed, nothing to do.")


# -----------------------------
# 🚀 NOTES
# -----------------------------
# - Requires GPU-enabled JAX:
#   pip install "jax[cuda12]"
#
# - Performance tips:
#   - Increase EPS (e.g., 5e-2) → faster, less precise
#   - Reduce N_SUBSAMPLE (e.g., 30) → huge speedup
#   - Use batch_size ~16–64 depending on GPU memory
#
# - Full 10k x 10k matrix is still very heavy:
#   → Prefer kNN graph or clustering instead

