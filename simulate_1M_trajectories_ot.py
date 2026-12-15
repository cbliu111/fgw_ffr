#!/usr/bin/env python3
"""
Simulate 1,000,000 trajectories using the OT-trained model and save to disk.
Uses batched simulation to fit in GPU memory, stores as float16 to save disk space.
"""

import numpy as np
import anndata
import torch
import torch.nn as nn
import torchsde
import time
from pathlib import Path
from tqdm import tqdm
from sklearn.mixture import GaussianMixture

# ========== Config ==========
MODEL_PATH = Path("/root/autodl-tmp/train/force_field_model_ot.pt")
EMBEDDING_PATH = Path("/root/autodl-tmp/data/umap_3d_embedding.npy")
DATA_PATH = Path("/root/autodl-tmp/data/cell_data_FGW.h5ad")
SIM_DIR = Path("/root/autodl-tmp/sim")
SIM_DIR.mkdir(parents=True, exist_ok=True)

N_TRAJ = 1_000_000
N_TIMESTEPS = 500
SIGMA = 0.25
TIME_HORIZON = 4.0
BATCH_SIZE = 5000

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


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


# ========== SDE ==========

class ForceFieldSDE(nn.Module):
    noise_type = "diagonal"
    sde_type = "ito"

    def __init__(self, flow, score, dim=3, sigma=0.25):
        super().__init__()
        self.flow = flow
        self.score = score
        self.dim = dim
        self.sigma = sigma

    def f(self, t, y):
        if t.dim() == 0:
            t_exp = t.repeat(y.shape[0])
        else:
            t_exp = t.squeeze(-1) if t.dim() > 1 else t
        inp = torch.cat([y, t_exp[:, None]], dim=-1)
        return self.flow(inp) + self.score(inp)

    def g(self, t, y):
        return torch.full_like(y, self.sigma)


# ========== Load model ==========

def strip_compiled_prefix(state_dict):
    return {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}


print("Loading model...")
ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
dim = ckpt["model_config"]["dim"]

flow = MLP(dim=dim, time_varying=True, w=1024).to(device)
score = MLP(dim=dim, time_varying=True, w=1024).to(device)
flow.load_state_dict(strip_compiled_prefix(ckpt["flow_model_state_dict"]))
score.load_state_dict(strip_compiled_prefix(ckpt["score_model_state_dict"]))
flow.eval()
score.eval()

sde = ForceFieldSDE(flow, score, dim=dim, sigma=SIGMA)

# ========== Load data ==========

print("Loading embedding...")
embedding = np.load(EMBEDDING_PATH)
adata = anndata.read_h5ad(DATA_PATH)
time_obs = adata.obs["time"]
time_numeric = time_obs.astype(str).astype(float) if time_obs.dtype.name == "category" else time_obs
unique_times = sorted(time_numeric.unique())

mask_t0 = time_numeric == unique_times[0]
x0_pool = embedding[mask_t0]
print(f"  Time 0 cells: {x0_pool.shape[0]}")

# ========== Fit GMM on t=0 data ==========

print("\nFitting Gaussian Mixture Model on t=0 cells...")
best_bic = np.inf
best_gmm = None
for n_comp in range(2, 11):
    gmm = GaussianMixture(n_components=n_comp, covariance_type="full", random_state=42)
    gmm.fit(x0_pool)
    bic = gmm.bic(x0_pool)
    print(f"  n_components={n_comp}: BIC={bic:.1f}")
    if bic < best_bic:
        best_bic = bic
        best_gmm = gmm

print(f"  Selected: {best_gmm.n_components} components (BIC={best_bic:.1f})")

# ========== Simulate in batches ==========

ts = torch.linspace(0, TIME_HORIZON, N_TIMESTEPS, device=device)
n_batches = (N_TRAJ + BATCH_SIZE - 1) // BATCH_SIZE

# Preallocate output array (float16 to save memory: ~3GB for 1M trajs)
all_traj = np.empty((N_TIMESTEPS, N_TRAJ, dim), dtype=np.float16)

np.random.seed(42)
print(f"\nSimulating {N_TRAJ:,} trajectories in {n_batches} batches...")
t_start = time.time()

for b in tqdm(range(n_batches), desc="Simulating"):
    i0 = b * BATCH_SIZE
    i1 = min(i0 + BATCH_SIZE, N_TRAJ)
    bs = i1 - i0

    x0_samples, _ = best_gmm.sample(bs)
    x0_batch = torch.tensor(x0_samples, dtype=torch.float32, device=device)

    with torch.no_grad():
        traj_batch = torchsde.sdeint(
            sde, x0_batch, ts=ts,
            dt=TIME_HORIZON / N_TIMESTEPS,
            method="euler",
        )  # (T, bs, 3)

    all_traj[:, i0:i1, :] = traj_batch.cpu().numpy().astype(np.float16)
    del traj_batch

elapsed = time.time() - t_start
print(f"\nSimulation complete in {elapsed/60:.1f} min ({elapsed:.0f}s)")
print(f"Rate: {N_TRAJ / elapsed:.0f} traj/s")

# ========== Save ==========

out_path = SIM_DIR / "trajectories_1M_ot.npz"
print(f"Saving to {out_path} ...")
np.savez(out_path, trajectories=all_traj)
size_gb = out_path.stat().st_size / 1e9
print(f"Saved: {out_path} ({size_gb:.2f} GB)")
print(f"Shape: {all_traj.shape} (dtype={all_traj.dtype})")
