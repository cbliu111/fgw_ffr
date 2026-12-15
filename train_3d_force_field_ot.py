#!/usr/bin/env python3
"""
Train a neural network to approximate force fields for 3D UMAP cell data.
Uses optimal transport (OT) coupling for paired sampling between consecutive time points.

OT plans are precomputed for every pair of consecutive time points over all data.
During training, batches are sampled from these precomputed OT coupling plans,
ensuring that (x0, x1) pairs respect the optimal transport structure.

Based on Schrödinger Bridge Conditional Flow Matching approach.
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import anndata
import torch
import torch.nn as nn
from pathlib import Path
import time

import ot as pot  # POT library for optimal transport


# ==========================================
# Model and Flow Matching Implementations
# ==========================================

class MLP(nn.Module):
    """Multi-layer perceptron with time-varying input."""
    def __init__(self, dim, time_varying=True, w=64):
        super().__init__()
        self.time_varying = time_varying
        input_dim = dim + 1 if time_varying else dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, w),
            nn.SiLU(),
            nn.Linear(w, w),
            nn.SiLU(),
            nn.Linear(w, w),
            nn.SiLU(),
            nn.Linear(w, dim),
        )

    def forward(self, x):
        return self.net(x)


def torch_wrapper(model):
    """Wrap model to work with torchdyn NeuralODE."""
    class Wrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, t, x):
            if t.dim() == 0:
                t = t.repeat(x.shape[0])
            return self.model(torch.cat([x, t[:, None]], dim=-1))

    return Wrapper(model)


class SchrodingerBridgeConditionalFlowMatcher:
    """Schrödinger Bridge Conditional Flow Matcher."""
    def __init__(self, sigma=0.25):
        self.sigma = sigma

    def compute_lambda(self, t):
        return torch.sqrt(t * (1 - t + 1e-8))

    def sample_location_and_conditional_flow(self, x0, x1, return_noise=False):
        t = torch.rand(x0.shape[0], device=x0.device)
        t_expanded = t[:, None]
        xt = (1 - t_expanded) * x0 + t_expanded * x1
        ut = x1 - x0

        if return_noise:
            noise = torch.randn_like(xt) * self.sigma
            xt_noisy = xt + noise
            eps = noise / self.sigma
            return t, xt_noisy, ut, eps

        return t, xt, ut


# ==========================================
# Optimal Transport Plan Precomputation
# ==========================================

def compute_ot_plans(data_pairs, reg=0.05, reg_m=1.0, normalize_cost=True):
    """
    Precompute unbalanced entropic OT plans for consecutive time point pairs.

    Uses Sinkhorn-unbalanced with KL marginal penalty (reg_m) to allow
    soft marginal constraints — avoids forced one-to-many assignments
    when some cells have no good match in the adjacent time point.

    Args:
        data_pairs: list of (x0, x1) numpy arrays for each consecutive time pair
        reg: entropic regularization parameter
        reg_m: marginal relaxation parameter (KL penalty on marginal deviation)
        normalize_cost: whether to normalize cost matrix

    Returns:
        ot_plans: list of OT plan matrices (pi) for each time pair
    """
    ot_plans = []
    for idx, (x0, x1) in enumerate(data_pairs):
        n0, n1 = x0.shape[0], x1.shape[0]
        a = pot.unif(n0)
        b = pot.unif(n1)

        M = torch.cdist(
            torch.from_numpy(x0).float(),
            torch.from_numpy(x1).float()
        ).pow(2).numpy()

        if normalize_cost:
            M = M / M.max()

        print(f"  Computing unbalanced OT plan for time pair {idx}→{idx+1} "
              f"({n0} × {n1} points, reg={reg}, reg_m={reg_m})...")

        pi = pot.sinkhorn_unbalanced(a, b, M, reg=reg, reg_m=reg_m,
                                     numItermax=int(1e6))

        if not np.all(np.isfinite(pi)):
            print(f"  WARNING: Non-finite entries in OT plan {idx}, falling back to uniform.")
            pi = np.ones((n0, n1)) / (n0 * n1)

        # Normalize so it sums to 1 (unbalanced OT may not preserve mass)
        pi = pi / pi.sum()

        ot_plans.append(pi)
        print(f"    Done. Plan shape: {pi.shape}, sum={pi.sum():.6f}, "
              f"nnz(>1e-10)={np.sum(pi > 1e-10)}")

    return ot_plans


def precompute_ot_sampling(ot_plans, data_pairs, device):
    """
    Precompute CDFs and move all sampling data to GPU for zero-transfer training.

    Returns:
        ot_samples: list of (cdf_gpu, x0_gpu, x1_gpu, n_cols) tuples
    """
    ot_samples = []
    for idx, pi in enumerate(ot_plans):
        p = pi.flatten()
        p = p / p.sum()
        cdf = np.cumsum(p)
        cdf[-1] = 1.0
        cdf_gpu = torch.from_numpy(cdf).float().to(device)
        x0_gpu = torch.from_numpy(data_pairs[idx][0]).float().to(device)
        x1_gpu = torch.from_numpy(data_pairs[idx][1]).float().to(device)
        n_cols = pi.shape[1]
        ot_samples.append((cdf_gpu, x0_gpu, x1_gpu, n_cols))
        print(f"  Precomputed CDF for pair {idx} ({cdf.shape[0]} entries, on {device})")
    return ot_samples


def sample_from_ot_plan(precomputed, batch_size):
    """
    Sample (x0, x1) pairs entirely on GPU using torch.searchsorted.
    """
    cdf_gpu, x0_gpu, x1_gpu, n_cols = precomputed
    n_total = cdf_gpu.shape[0]

    u = torch.rand(batch_size, device=cdf_gpu.device)
    choices = torch.searchsorted(cdf_gpu, u).clamp(0, n_total - 1)
    i = torch.div(choices, n_cols, rounding_mode='trunc')
    j = choices % n_cols
    return x0_gpu[i], x1_gpu[j]


# ==========================================
# Temporal Smoothness Regularization
# ==========================================

def temporal_smoothness_loss(flow_model, score_model, xt, t, dt=0.05):
    """
    Penalize rapid changes in the drift field across nearby time points.

    For a batch of (xt, t), evaluate the flow and score at t and t+dt,
    and penalize ||F(x,t+dt) - F(x,t)||^2 where F = flow + score.

    This encourages the learned force field to be smooth in time,
    preventing discontinuous jumps between time segments.
    """
    t_shifted = (t + dt).clamp(0, t.max())
    # Only regularize where shift is meaningful (not clamped)
    valid = (t + dt) <= t.max()
    if valid.sum() < 2:
        return torch.tensor(0.0, device=xt.device)

    xt_v = xt[valid]
    t_v = t[valid]
    t_s = t_shifted[valid]

    xt_t0 = torch.cat([xt_v, t_v[:, None]], dim=-1)
    xt_t1 = torch.cat([xt_v, t_s[:, None]], dim=-1)

    with torch.no_grad():
        f0 = flow_model(xt_t0) + score_model(xt_t0)
    f1 = flow_model(xt_t1) + score_model(xt_t1)

    return torch.mean((f1 - f0) ** 2)


# ==========================================
# OT-Based Batch Construction
# ==========================================

def get_batch_ot(flow_model, ot_samples, bs, n_times, return_noise=False):
    """
    Construct a batch by sampling from precomputed OT plan CDFs (all on GPU).
    """
    ts = []
    xts = []
    uts = []
    noises = []

    for idx in range(n_times - 1):
        x0, x1 = sample_from_ot_plan(ot_samples[idx], bs)

        if return_noise:
            t, xt, ut, eps = flow_model.sample_location_and_conditional_flow(
                x0, x1, return_noise=True
            )
            noises.append(eps)
        else:
            t, xt, ut = flow_model.sample_location_and_conditional_flow(x0, x1)

        ts.append(t + idx)
        xts.append(xt)
        uts.append(ut)

    t = torch.cat(ts)
    xt = torch.cat(xts)
    ut = torch.cat(uts)

    if return_noise:
        noises = torch.cat(noises)
        return t, xt, ut, noises
    return t, xt, ut


# ==========================================
# Checkpoint / Plot Helper
# ==========================================

def _save_checkpoint_and_plot(iteration, flow, score, optimizer,
                               save_dir, dim, sigma, n_times, alpha_smooth,
                               unique_times, batch_size, max_lr,
                               n_iterations, ot_reg, embedding,
                               flow_losses, score_losses, total_losses):
    """Save model checkpoint and update loss plot."""
    checkpoint = {
        'flow_model_state_dict': flow.state_dict(),
        'score_model_state_dict': score.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'iteration': iteration,
        'model_config': {
            'dim': dim, 'sigma': sigma, 'n_times': n_times,
            'unique_times': unique_times, 'batch_size': batch_size,
            'max_lr': max_lr, 'n_iterations': n_iterations,
            'lr_schedule': 'cosine', 'ot_reg': ot_reg,
            'ot_reg_m': ot_reg, 'ot_type': 'unbalanced',
            'alpha_smooth': alpha_smooth,
        },
        'losses': {
            'flow_losses': flow_losses,
            'score_losses': score_losses,
            'total_losses': total_losses,
        },
        'umap_stats': {
            'mean': embedding.mean(axis=0).tolist(),
            'std': embedding.std(axis=0).tolist(),
        },
    }
    torch.save(checkpoint, save_dir / "force_field_model_ot.pt")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ep = range(len(flow_losses))
    axes[0].plot(ep, flow_losses, 'b-', linewidth=1, alpha=0.7)
    axes[0].set_title(f'Flow Loss (MSE) - iter {iteration}', fontsize=12)
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(ep, score_losses, 'r-', linewidth=1, alpha=0.7)
    axes[1].set_title(f'Score Loss (MSE) - iter {iteration}', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    axes[2].plot(ep, total_losses, 'g-', linewidth=1, alpha=0.7)
    axes[2].set_title(f'Total Loss - iter {iteration}', fontsize=12)
    axes[2].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / "training_losses_ot.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  💾 Checkpoint & loss plot saved at iteration {iteration}")


# ==========================================
# Main Training
# ==========================================

def main():
    data_path = Path("/root/autodl-tmp/data/cell_data_FGW.h5ad")
    embedding_path = Path("/root/autodl-tmp/data/umap_3d_embedding.npy")
    save_dir = Path("/root/autodl-tmp/train")
    save_dir.mkdir(parents=True, exist_ok=True)

    # Load precomputed UMAP embedding (shared across training, simulation, plotting)
    print("Loading precomputed UMAP embedding...")
    embedding = np.load(embedding_path)
    print(f"  Embedding shape: {embedding.shape}")

    adata = anndata.read_h5ad(data_path)
    time_obs = adata.obs["time"]
    time_numeric = time_obs.astype(str).astype(float) if time_obs.dtype.name == 'category' else time_obs

    # Standardize
    if np.abs(embedding.mean(axis=0)).max() > 0.01:
        print("  Standardizing embedding...")
        embedding = (embedding - embedding.mean(axis=0)) / embedding.std(axis=0)

    # Group by time points
    unique_times = sorted(time_numeric.unique())
    n_times = len(unique_times)
    print(f"Number of time points: {n_times}")
    print(f"Time values: {unique_times}")

    X = []
    for t_val in unique_times:
        mask = time_numeric == t_val
        X.append(embedding[mask])
        print(f"  Time {t_val}: {mask.sum()} cells")

    # Build consecutive time pairs
    data_pairs = [(X[t], X[t + 1]) for t in range(n_times - 1)]

    # ==========================================
    # Precompute OT Plans
    # ==========================================
    print("\n" + "=" * 60)
    print("Precomputing OT plans for all consecutive time pairs...")
    print("=" * 60)

    ot_reg = 0.05
    ot_reg_m = 1.0
    ot_plans = compute_ot_plans(data_pairs, reg=ot_reg, reg_m=ot_reg_m,
                                normalize_cost=True)

    # ==========================================
    # Training Setup
    # ==========================================
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"Using device: {device}")

    # Precompute flattened probability distributions and move data to GPU
    print("\nPrecomputing sampling distributions (GPU-resident)...")
    ot_samples = precompute_ot_sampling(ot_plans, data_pairs, device)
    print(f"  Precomputed {len(ot_samples)} sampling distributions.\n")

    # Free large OT plan matrices to save memory (save first)
    np.save(save_dir / "ot_plans.npy", np.array(ot_plans, dtype=object), allow_pickle=True)
    print(f"OT plans saved to: {save_dir / 'ot_plans.npy'}")
    del ot_plans

    batch_size = 256
    dim = 3
    sigma = 0.25
    max_lr = 1e-4
    n_iterations = 10000

    # Initialize models (torch.compile fuses MLP ops for faster forward/backward)
    flow = MLP(dim=dim, time_varying=True, w=1024).to(device)
    score = MLP(dim=dim, time_varying=True, w=1024).to(device)
    if hasattr(torch, 'compile'):
        flow = torch.compile(flow)
        score = torch.compile(score)

    optimizer = torch.optim.AdamW(
        list(flow.parameters()) + list(score.parameters()), max_lr
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_iterations)

    model = SchrodingerBridgeConditionalFlowMatcher(sigma=sigma)

    flow_losses = []
    score_losses = []
    total_losses = []

    print(f"\nTraining for {n_iterations} iterations...")
    print(f"Batch size: {batch_size} per time pair, Sigma: {sigma}, "
          f"Max LR: {max_lr}, LR Schedule: cosine")
    print(f"Unbalanced OT: reg={ot_reg}, reg_m={ot_reg_m}")
    print(f"Temporal smoothness regularization: alpha=0.1, dt=0.25")

    alpha_smooth = 0.1
    start_time = time.time()

    for i in range(n_iterations):
        optimizer.zero_grad(set_to_none=True)

        t, xt, ut, eps = get_batch_ot(
            model, ot_samples, batch_size, n_times,
            return_noise=True
        )

        lambda_t = model.compute_lambda(t % 1)
        xt_t = torch.cat([xt, t[:, None]], dim=-1)
        vt = flow(xt_t)
        st = score(xt_t)

        flow_loss = torch.mean((vt - ut) ** 2)
        score_loss = torch.mean((lambda_t[:, None] * st + eps) ** 2)

        # Temporal smoothness: penalize drift discontinuity across time
        smooth_loss = temporal_smoothness_loss(flow, score, xt, t, dt=0.25)

        loss = flow_loss + score_loss + alpha_smooth * smooth_loss
        loss.backward()
        optimizer.step()
        scheduler.step()

        flow_losses.append(flow_loss.item())
        score_losses.append(score_loss.item())
        total_losses.append(loss.item())

        if (i + 1) % 100 == 0:
            elapsed = time.time() - start_time
            eta = elapsed / (i + 1) * (n_iterations - i - 1)
            print(f"Iteration {i+1}/{n_iterations}: flow={flow_loss.item():.4f}, "
                  f"score={score_loss.item():.4f}, smooth={smooth_loss.item():.4f}, "
                  f"total={loss.item():.4f} "
                  f"[elapsed {elapsed/60:.1f}m, ETA {eta/60:.1f}m]")

        # Save checkpoint and interim loss plot every 5000 iterations
        if (i + 1) % 5000 == 0:
            _save_checkpoint_and_plot(i + 1, flow, score, optimizer,
                                      save_dir, dim, sigma, n_times, alpha_smooth,
                                      unique_times, batch_size, max_lr,
                                      n_iterations, ot_reg, embedding,
                                      flow_losses, score_losses, total_losses)

    print("\nTraining complete!")

    # ==========================================
    # Save Models
    # ==========================================
    print("Saving models...")
    torch.save({
        'flow_model_state_dict': flow.state_dict(),
        'score_model_state_dict': score.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'model_config': {
            'dim': dim,
            'sigma': sigma,
            'n_times': n_times,
            'unique_times': unique_times,
            'batch_size': batch_size,
            'max_lr': max_lr,
            'n_iterations': n_iterations,
            'lr_schedule': 'cosine',
            'ot_reg': ot_reg,
        },
        'losses': {
            'flow_losses': flow_losses,
            'score_losses': score_losses,
            'total_losses': total_losses,
        },
        'umap_stats': {
            'mean': embedding.mean(axis=0).tolist(),
            'std': embedding.std(axis=0).tolist(),
        },
    }, save_dir / "force_field_model_ot.pt")
    print(f"Model saved to: {save_dir / 'force_field_model_ot.pt'}")

    # ==========================================
    # Plot Losses
    # ==========================================
    print("Plotting losses...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    epochs = range(len(flow_losses))

    axes[0].plot(epochs, flow_losses, 'b-', linewidth=1, alpha=0.7)
    axes[0].set_title('Flow Loss (MSE)', fontsize=12)
    axes[0].set_xlabel('Iteration')
    axes[0].set_ylabel('Loss')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, score_losses, 'r-', linewidth=1, alpha=0.7)
    axes[1].set_title('Score Loss (MSE)', fontsize=12)
    axes[1].set_xlabel('Iteration')
    axes[1].set_ylabel('Loss')
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, total_losses, 'g-', linewidth=1, alpha=0.7)
    axes[2].set_title('Total Loss', fontsize=12)
    axes[2].set_xlabel('Iteration')
    axes[2].set_ylabel('Loss')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / "training_losses_ot.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Loss plot saved to: {save_dir / 'training_losses_ot.png'}")

    # Also save loss curves as numpy for further analysis
    np.savez(save_dir / "losses_ot.npz",
             flow_losses=np.array(flow_losses),
             score_losses=np.array(score_losses),
             total_losses=np.array(total_losses))

    print(f"\n✅ All outputs saved to: {save_dir}")


if __name__ == "__main__":
    main()
