#!/usr/bin/env python3
"""
Simulate 1000 trajectories using the OT-trained model and produce
trajectory-data alignment plots.
"""

import numpy as np
import anndata
import torch
import torch.nn as nn
import torchsde
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

# ========== Config ==========
MODEL_PATH = Path("/root/autodl-tmp/train/force_field_model_ot.pt")
EMBEDDING_PATH = Path("/root/autodl-tmp/data/umap_3d_embedding.npy")
DATA_PATH = Path("/root/autodl-tmp/data/cell_data_FGW.h5ad")
SIM_DIR = Path("/root/autodl-tmp/sim")
SIM_DIR.mkdir(parents=True, exist_ok=True)

N_TRAJ = 1000
N_TIMESTEPS = 500
SIGMA = 0.25
TIME_HORIZON = 4.0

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

# ========== Simulate ==========

np.random.seed(42)
idx = np.random.choice(x0_pool.shape[0], size=N_TRAJ, replace=True)
x0_batch = torch.tensor(x0_pool[idx], dtype=torch.float32, device=device)
ts = torch.linspace(0, TIME_HORIZON, N_TIMESTEPS, device=device)

print(f"Simulating {N_TRAJ} trajectories...")
with torch.no_grad():
    traj = torchsde.sdeint(sde, x0_batch, ts=ts, dt=TIME_HORIZON / N_TIMESTEPS, method="euler")

traj_np = traj.cpu().numpy()  # (500, 1000, 3)
np.savez(SIM_DIR / "trajectories_1k_ot.npz", trajectories=traj_np)
print(f"Saved: {SIM_DIR / 'trajectories_1k_ot.npz'}, shape={traj_np.shape}")

# ========== Alignment Plot ==========

print("Plotting alignment...")
starts = traj_np[0, :, :]
ends = traj_np[-1, :, :]

fig = plt.figure(figsize=(16, 14))
ax = fig.add_subplot(111, projection="3d")

for i in range(N_TRAJ):
    path = traj_np[:, i, :]
    ax.plot(path[:, 0], path[:, 1], path[:, 2], color="gray", alpha=0.15, linewidth=0.5)

time_min, time_max = time_numeric.min(), time_numeric.max()
scatter = ax.scatter(
    embedding[:, 0], embedding[:, 1], embedding[:, 2],
    c=time_numeric, cmap="Spectral", s=8, alpha=0.85, depthshade=True,
    vmin=time_min, vmax=time_max, edgecolors="none",
)
cbar = plt.colorbar(scatter, shrink=0.3)
cbar.set_ticks(unique_times)

ax.scatter(starts[:, 0], starts[:, 1], starts[:, 2],
           c="none", s=80, marker="o", edgecolors="red", linewidths=1, alpha=0.5,
           label="Trajectory starts")
ax.scatter(ends[:, 0], ends[:, 1], ends[:, 2],
           c="none", s=80, marker="X", edgecolors="blue", linewidths=1.5, alpha=0.5,
           label="Trajectory ends")

ax.set_xlabel("UMAP 1", fontsize=13)
ax.set_ylabel("UMAP 2", fontsize=13)
ax.set_zlabel("UMAP 3", fontsize=13)
ax.set_title("Simulated Trajectories + Observed Cells (3D UMAP, OT model)", fontsize=14)
ax.legend(loc="upper right", fontsize=10)
ax.view_init(elev=20, azim=243, roll=0)
ax.set_axis_off()
plt.tight_layout()
plt.savefig(SIM_DIR / "trajectory_data_alignment_ot.png", dpi=300, bbox_inches="tight")
plt.savefig(SIM_DIR / "trajectory_data_alignment_ot.svg", transparent=True, dpi=300, bbox_inches="tight")
plt.close()
print(f"Saved: {SIM_DIR / 'trajectory_data_alignment_ot.png'}")
print(f"Saved: {SIM_DIR / 'trajectory_data_alignment_ot.svg'}")

# ========== Stats ==========

disp = np.sqrt(np.sum((ends - starts) ** 2, axis=1))
print(f"\nAlignment stats:")
print(f"  Start centroid: ({starts.mean(0)[0]:+.3f}, {starts.mean(0)[1]:+.3f}, {starts.mean(0)[2]:+.3f})")
print(f"  End centroid:   ({ends.mean(0)[0]:+.3f}, {ends.mean(0)[1]:+.3f}, {ends.mean(0)[2]:+.3f})")
print(f"  Mean displacement: {disp.mean():.3f} +/- {disp.std():.3f}")
print(f"  Data centroid:  ({embedding.mean(0)[0]:+.3f}, {embedding.mean(0)[1]:+.3f}, {embedding.mean(0)[2]:+.3f})")
