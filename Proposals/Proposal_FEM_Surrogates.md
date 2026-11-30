# Proposal: When does a deep learning surrogate beat POD for hyperelastic FEM?

Dec 1, 2026 · [author]

*This is the full working plan. A one-page version for Canvas is in `Proposal_FEM_Surrogates_1page.md`.*

## Group, domain and task

**Group:** \[member 1\], \[member 2\], \[member 3\], \[member 4\] (up to 4, as listed on Canvas).

**Domain:** computational solid mechanics. Finite element (FEM) simulations of hyperelastic materials are accurate but slow, because every solve needs Newton iterations and often several load steps. In design studies the same simulation is repeated for many geometries, so a fast surrogate model is attractive.

**Task:** predict the displacement field and the von Mises stress field of a 2D Neo-Hookean plate with one circular hole under tension, for unseen hole positions and sizes. We compare a classical non-intrusive reduced-order surrogate (POD with a Gaussian process) against a deep learning surrogate (U-Net), and both against FEM itself, counting all costs: generating the FEM training data, tuning, training, and evaluation.

## Research question

**With the same number of FEM training simulations, when is a U-Net surrogate more accurate and cheaper overall than a POD-based surrogate, and how does this depend on the amount of geometry variation and the strength of the nonlinearity?**

Sub-questions:

1. How does the error of each method (full field and peak stress) decrease with the number of training simulations?
2. After how many evaluations does each surrogate pay off compared to running FEM directly (break-even point)?
3. How well does each method extrapolate to geometries outside the training range?

Hypotheses (our expectations, not results):

- H1. For a fixed geometry with only the load varying, the solution set is smooth and low-dimensional. POD with a Gaussian process then reaches an accuracy comparable to the U-Net at a fraction of the training cost.
- H2. When the hole moves and changes size, features translate across the domain. Theory on reduced-order models predicts that linear methods such as POD then need many modes, so we expect the POD error to stall while the U-Net keeps improving with more data. The question we want to answer is not whether this happens but at which data size the U-Net overtakes POD, and at what cost.
- H3. For both methods the largest errors occur in the peak stress at the hole boundary, and the gap between field error and peak-stress error grows with the load level.
- H4. POD pays off after far fewer evaluations than the U-Net, because its training cost is negligible. The U-Net only pays off in settings where it is clearly more accurate.
- H5. Outside the training range of hole positions and radii, both methods degrade, POD more strongly, because a Gaussian process reverts to its mean away from the data.
- H6. Removing the skip connections from the U-Net (leaving a convolutional autoencoder) mainly increases the error in the peak stress at the hole boundary, while the overall field error changes less. Skip connections carry fine, high-frequency detail past the bottleneck, and the stress peak is exactly such a detail.

## Dataset and data acquisition

We generate our own data with scikit-fem and Gmsh (pure Python, no FEniCS installation needed). Values marked \* are starting guesses, to be tuned in a pilot run.

| Choice | Setting | Why |
| --- | --- | --- |
| Domain | Unit square with one circular hole | Classic stress-concentration benchmark. |
| Geometry parameters | Hole centre x, y in \[0.3, 0.7\]\*, radius r in \[0.08, 0.2\]\*. Every sample keeps at least 0.05 between the hole and the plate edge | Three parameters keep POD with a Gaussian process feasible and make the variation easy to control. The margin keeps all geometries valid. |
| Material | Compressible Neo-Hookean, plane strain, E = 1, ν = 0.3\* | Simplest and most widely used hyperelastic model. Standard examples exist in FEM libraries. |
| Boundary conditions | Left edge fixed in x, the point (0, 0.5) also fixed in y, right edge displaced by δ in x | Removes rigid body motion so the solution is unique, and keeps the problem symmetric about the horizontal midline. |
| Load levels | Small: δ = 1%\* (nearly linear). Large: δ = 20%\* (strongly nonlinear) | Lets us test how the result depends on the strength of the nonlinearity. |
| Solver | Newton-Raphson, tolerance 1e-8, 5 to 10 load steps for the large load\* | Standard for hyperelasticity. Load stepping avoids convergence failures. |
| Mesh | Triangles from Gmsh, about 5,000 nodes\*, refined near the hole | Fine enough to resolve the stress peak. |
| Grid output | u_x, u_y and von Mises stress interpolated to a 128x128 grid, zero inside the hole, plus a binary mask | One common grid for POD and U-Net, so no geometric mapping is needed. At 128x128 the smallest hole is about 20 pixels wide. |
| Generator check | Small central hole (r = 0.05) at the small load: the peak stress should be close to 3 times the applied stress (slightly higher because of the finite plate width) | Known linear-elastic result (Kirsch). Only valid for a small hole and small load. |
| Seeds | numpy SeedSequence keyed by (split, load level, index), config saved with each file | Splits never share geometries and every sample can be regenerated. |

| Split | Geometry | Simulations per load level |
| --- | --- | --- |
| Train pool | in range | 800 (subsets of 50, 200, 800) |
| Validation | in range | 100 |
| Test in distribution | in range | 200 |
| Test out of distribution | r in (0.2, 0.25\], or centre in \[0.2, 0.3) or (0.7, 0.8\] with r ≤ 0.15, always with the 0.05 edge margin | 100 |
| Fixed-geometry set | central hole, r = 0.15, load magnitude and direction varied | 300 |

In total about 2,700 simulations of a few seconds each, which fits on a laptop CPU in a few hours.

## Models and regularization

| Model | Input | Output | Role |
| --- | --- | --- | --- |
| POD + Gaussian process | (x, y, r) of the hole | coefficients of the first k POD modes, reconstructed to the grid | Non-intrusive classical baseline. k chosen at 99.9% captured energy, also swept. |
| U-Net | 128x128 signed distance field of the hole (plus load parameters in the fixed-geometry set) | 128x128 fields u_x, u_y, von Mises | Deep learning surrogate, 4 levels, about 1 to 2 M parameters\*. |
| Convolutional autoencoder (U-Net without skip connections) | same as U-Net | same as U-Net | Architecture ablation. Same depth and width as the U-Net, so the only difference is the skip connections. |
| FEM on a coarser mesh | geometry | full solution | Speed and accuracy reference, included in the cost plots. |
| GNN on the FEM mesh (stretch goal) | mesh graph with node coordinates | nodal fields | Only if the core study is complete. Not part of the core results. |

**Why these models (link to the course).** All three surrogates compress the solution and rebuild it, which gives a ladder of design choices:

1. POD compresses linearly. An optimally trained linear autoencoder spans the same subspace as POD.
2. The convolutional autoencoder compresses nonlinearly, but all information must pass through the bottleneck.
3. The U-Net adds skip connections that pass fine detail past the bottleneck (as in residual networks).

Comparing these three shows which design choice is responsible for any accuracy gain, especially at the stress peak (H6). A second argument explains H2 in advance: convolutions are translation equivariant, so when the hole shifts, the response of a CNN shifts with it and the same filters apply everywhere. POD has no such structure and needs separate modes for each hole position. This links the study to convolutional networks, residual networks and autoencoders from the course.

Regularization for the U-Net: weight decay, early stopping on the validation set, and mirroring about the horizontal midline (with sign flip of u_y), which is a physically valid augmentation for this symmetric problem. The loss is MSE on the material domain only (masked), with an extra weight on the region close to the hole. Adam with learning rate 1e-3 and cosine decay\*.

Hyperparameter tuning gets a fixed budget per method (at most 10 configurations\*), and its time counts as part of the training cost.

## Planned experiments

1. **Fixed-geometry control.** Fixed geometry, varying load. Compare POD + Gaussian process with the U-Net (H1). The setup is inspired by Mendizabal et al. (2019), who compared a U-Net with an intrusive POD model (reduced equations solved online) on fixed geometries and found the U-Net about 40 times faster at similar error. Our POD variant is non-intrusive, so its online cost is only a regression and a matrix product. We therefore expect a different trade-off, and report how our results relate to theirs.
2. **Main experiment.** Hole position and radius vary. Train both models on 50, 200 and 800 simulations, for both load levels. Each setting is repeated 3 times with a different random training subset (and, for the U-Net, a different initialization). Plot error against number of training simulations (H2, H3).
3. **Out of distribution.** Evaluate the models from experiment 2 on the out-of-distribution test set (H5).
4. **Cost analysis.** Measure FEM time per simulation t_FEM, tuning plus training time t_train and inference time t_inf. Plot error against total cost (Pareto front) for POD, U-Net and coarse-mesh FEM, and compute the break-even number of evaluations N_be = (N_train · t_FEM + t_train) / (t_FEM − t_inf) (H4).
5. **POD modes.** Error against number of POD modes, to show where POD stalls when the hole moves (H2).
6. **Architecture ablation.** U-Net with and without skip connections, at 200 training simulations, large load, 3 repetitions. Compare the field error, the peak-stress error and the error near the hole (H6).
7. **Optional: regularization ablation.** Mirror augmentation and the near-hole loss weight switched on and off at 50 and 200 training simulations. Only if experiments 1 to 6 are complete.

Metrics, averaged over test samples and reported as mean ± std over the 3 repetitions:

- Relative L2 error of the displacement field on the material domain.
- Relative error of the maximum von Mises stress, against both the grid-interpolated FEM field and the FEM value on the mesh.
- Relative L2 error of the von Mises stress in a band of width 0.05 around the hole.
- Interpolation floor: the error between the FEM solution on the mesh and its grid version, as the best error any grid-based model can reach.
- Wall-clock times on the same laptop. FEM and POD run on the CPU. The U-Net inference is measured on both CPU and GPU.

## Work plan

Roughly 3 to 4 hours per person per week.

| Week | Work | Who |
| --- | --- | --- |
| 1 to 7 Dec | Finish and submit proposal, set up repository | All |
| 8 to 14 Dec | FEM generator for one geometry, generator check against the Kirsch result | A, with B |
| 15 to 21 Dec | Generate the dataset, POD + GP working, U-Net working on a small subset, evaluation script | A data, B POD, C U-Net, D evaluation |
| 22 Dec to 4 Jan | Holidays, buffer. Run the fixed-geometry control if time allows | Light |
| 5 to 11 Jan | Main experiment, all settings and repetitions | B and C run, D collects |
| 12 to 18 Jan | Out-of-distribution test, cost analysis, skip-connection ablation, figures. Regularization ablation and GNN only if everything else is done | D leads, C runs the ablation, all help |
| 19 to 28 Jan | Report (max. 8 pages), poster, code ZIP with README | All |

## Risks, fallbacks and limitations

- **Newton fails to converge at the large load.** Use more load steps or lower the maximum strain. If it remains unstable, fall back to linear elasticity.
- **Grid interpolation blurs the stress peak.** We report the interpolation floor and the peak stress against the FEM mesh value, so this effect is visible and not mistaken for model error.
- **POD is handicapped by the zero-filled hole.** Zero filling creates a moving discontinuity that a linear basis represents poorly. A geometric mapping to a reference domain would be fairer to POD but is out of scope. We state this as a limitation.
- **Scope.** The core (experiments 1 to 6) is fixed now. Everything else, including the regularization ablation and the GNN, is optional.

## References

- Mendizabal, Márquez-Neila, Cotin (2019). [Simulation of hyperelastic materials in real-time using deep learning](https://arxiv.org/abs/1904.06197). Medical Image Analysis. U-Net versus intrusive POD on fixed geometries. Inspiration for experiment 1.
- [Learning constitutive models from microstructural simulations via a non-intrusive reduced basis method: extension to geometrical parameterizations](https://arxiv.org/abs/2206.13627) (2022). POD with a Gaussian process outperforms neural networks with geometry variation, for effective (homogenized) stress.
- [Performance of neural and polynomial operator surrogates](https://arxiv.org/abs/2604.00689) (2026). Cost-accuracy Pareto comparison including data generation cost, on a hyperelasticity problem with varying input fields.
- [Physics-informed graph neural networks to reconstruct local fields considering finite strain hyperelasticity](https://arxiv.org/abs/2507.05291) (2025). Plates with a hole, linear and hyperelastic. Similar dataset design.
- Hesthaven, Ubbiali (2018). Non-intrusive reduced order modeling of nonlinear problems using neural networks. Journal of Computational Physics. Introduces POD with a neural network regressor. (cited from memory, not opened)
- Ronneberger, Fischer, Brox (2015). U-Net: Convolutional networks for biomedical image segmentation. MICCAI. (cited from memory, not opened)
- Gustafsson, McBain (2020). scikit-fem: A Python package for finite element assembly. Journal of Open Source Software. (cited from memory, not opened)

Note for the group: the claim that a systematic POD versus U-Net comparison with geometry variation and full cost accounting is missing is based on a short literature search. Check the first three references before stating it in the report.
