This is the code repository for analysis EMT using conditional force field reconstruction. 

### Method
For training the neural network, we utilize the Gaussian path reference process with known analytical path probability density, $R_t(x|z) = \mathcal{N} (x; h_t(x;z), \sigma^2 t(1-t))$, where $h_t(x;z)$ is some smooth function bypassing all the marginal points contained in $z$. For practice, we used $h_t(x; x_i, x_j) = [(t-i)x_j + (j-t)x_i]/(j-i), i < j \in (0, 1)$. Then, the conditional landscape gradient is 

$$
\nabla U_t(x|z) = \frac{h_t(x;z)-x}{\sigma^2(t(1-t))}
$$

and the conditional normalized probability flux is 

$$
v_t(x|z) = \dot{h}_t(x;z) + \frac{1-2t}{t(1-t)}(x-h_t(x;z))
$$

Use **optimal transport to match samples across all time points**, but define the OT objective using a **spline-based cost**, not a Euclidean pairwise distance. In other words, a candidate chain \(x_0 \rightarrow x_{12} \rightarrow x_{24} \rightarrow x_{36} \rightarrow x_{48}\) is judged by how good the **entire cubic spline path** is, rather than by how short each individual jump is.

The spline cost can be defined as the bending or acceleration energy of the cubic spline: \(C_{\text{spline}}(x_0,\dots,x_K)=\int_{t_0}^{t_K}\|\ddot{s}(t)\|^2\,dt\), where \(s(t)\) is the cubic spline passing through \(x_0,\dots,x_K\). This cost prefers trajectories that change velocity smoothly and avoids sharp turns at the observed marginal times.

Then solve multi-marginal OT using this spline cost: \(\gamma^\star=\arg\min_{\gamma\in\Pi(p_{t_0},\dots,p_{t_K})}\mathbb{E}_{(x_0,\dots,x_K)\sim\gamma}[C_{\text{spline}}(x_0,\dots,x_K)]\). After that, sample matched chains from \(\gamma^\star\), fit a cubic spline through each chain, and train conditional flow matching with \(x_t=s(t)\) and target velocity \(u_t=\dot{s}(t)\).

In plain language: **OT chooses the cross-time correspondences whose cubic spline path is smoothest**, not the correspondences with the smallest Euclidean jumps. The cubic spline then gives a continuous trajectory and a continuous velocity, so the learned drift is much less likely to jump at \(t=12,24,36,\dots\).

### Protocols 
1. Preprocess of data can be found in the file [preprocess code](code/contours_to_adata.ipynb). Some test codes for reading the raw images are included in [data reading code](code/read_image.ipynb). 

2. Fused Gromov-Wasserstain distance computation and embedding using [distance code](code/gw.py), and [embedding code](code/compute_embedding.py). 3D UMAP is used to embed the distance matrix into a 3D cell state space (or morphological space). Compared visualization of the different distance metrics, including cell painting style Euclidean distance, GW distance without the fluorescence texture, are included in [embedding compare code](code/compare_embeddings.py). 

3. Training with conditional force field reconstruction are in [train code](code/train_3d_force_field_ot.py) for the 3D cell state space. 

4. Sampling of trajectories using the trained force field is in [sim code](code/simulate_1M_trajectories_ot.py). 

5. The simulated trajectories are used to obtain the potential landscape and force field on grids using [landscape code](code/compute_3d_landscape_force_ot.py). 

6. Analysis of trajectories alignment to determine the major trajectory paths are in [align code](code/trajectories_align.py) and [pathway analysis code](code/trajectory_pathways_analysis.py). 

7. Visualization of the landscape isosurfaces is in [vis code](code/landscape_isosurface.py). 

8. Identification of global basins and computation of least action paths is in [least action code](code/basins_least_action_paths_global.py). 

9. Computation of biology-related features for interpretability is in [feature code](code/biological_features.py). 

10. Plotting of figures as in the paper is included in [plot code](code/plot_figures.ipynb). 

11. Analysis of 2D sliced planes for least action paths is contained in [slice plane code](code/plot_3d_embedding_trajectories_planes.py), [slice1](code/plot_slice_planes_trajectories.py), [slice2](code/slice_4basin_landscape.py), [slice3](code/slice_4basin_lap.py), [slice4](code/slice_basins_2d_lap.py), [slice5](code/slice_landscape_paths.py), [slice6](code/slice_paths.py). The codes are redundant. I'm not sure which one is used for actual plotting. 

### Maximum likelihood estimation of kinetic rate 
It follows from the likelihood of the observed transition history under a **continuous-time Markov model with constant rates**.

### Two-state derivation

Let $k=k_{AB}$. If the process is in $A$, the waiting time until the next transition to $B$ is exponentially distributed:
$$
f(\tau\mid k)=k e^{-k\tau}.
$$

Suppose you observe $n=N_{AB}$ completed waiting periods in $A$, with durations $\tau_1,\ldots,\tau_n$. Their likelihood contribution is
$$
\prod_{i=1}^n k e^{-k\tau_i}
=k^n e^{-k\sum_i\tau_i}.
$$

Now suppose there are also incomplete waiting periods—for example, recordings that end while the system is still in $A$. An incomplete period of duration $c_j$ tells you only that no transition occurred during that time. Its contribution is the survival probability
$$
P(\tau>c_j\mid k)=e^{-kc_j}.
$$

Combining the completed and incomplete periods, the part of the likelihood depending on $k$ is
$$
L(k)\propto k^{N_{AB}}e^{-kT_A},
\qquad
T_A=\sum_i\tau_i+\sum_j c_j.
$$
Here we condition on the starting states and assume the observation or stopping rule contributes no additional rate-dependent likelihood term.

Taking the logarithm,
$$
\ell(k)=N_{AB}\log k-kT_A+\text{constant}.
$$
Therefore,
$$
\frac{d\ell}{dk}=\frac{N_{AB}}{k}-T_A.
$$
Setting this to zero gives
$$
\boxed{\hat k_{AB}=\frac{N_{AB}}{T_A}.}
$$
For $N_{AB}>0$, the second derivative is negative,
$$
\frac{d^2\ell}{dk^2}=-\frac{N_{AB}}{k^2}<0,
$$
so this is the maximum. If $N_{AB}=0$ and $T_A>0$, the maximum occurs at $k=0$; that does **not** establish that the true rate is zero.

### Why this also works with competing transitions

If $A$ can transition to several states, its total escape rate is
$$
q_A=\sum_{j\ne A}k_{Aj}.
$$
A residence of duration $\tau$ followed specifically by a jump to $B$ has joint density
$$
k_{AB}e^{-q_A\tau}.
$$
Multiplying these contributions over the full history gives
$$
L\propto
\prod_A\prod_{B\ne A}
k_{AB}^{N_{AB}}e^{-k_{AB}T_A}.
$$
Thus, for freely estimated transition rates, maximizing with respect to each $k_{AB}$ again yields $N_{AB}/T_A$.

**Intuitively:** observed jumps favor a larger rate through the factor $k^{N_{AB}}$, while time spent waiting without a jump favors a smaller rate through $e^{-kT_A}$. Their balance gives events divided by time at risk.