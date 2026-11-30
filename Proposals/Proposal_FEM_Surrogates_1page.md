# Proposal: When does a deep learning surrogate beat POD for hyperelastic FEM?

**Group:** \[member 1\], \[member 2\], \[member 3\], \[member 4\]

## Application domain and task

Computational solid mechanics. FEM simulations of hyperelastic materials are accurate but slow, because each solve needs Newton iterations. We build surrogates that predict the displacement and von Mises stress fields of a 2D Neo-Hookean plate with one circular hole under tension, for unseen hole positions and radii. We compare a classical non-intrusive reduced-order model (POD with a Gaussian process) with a deep learning model (U-Net), and both with FEM, counting all costs: data generation, tuning, training and evaluation.

## Research question

With the same number of FEM training simulations, when is a U-Net surrogate more accurate and cheaper overall than a POD-based surrogate, and how does this depend on the amount of geometry variation and the strength of the nonlinearity? Sub-questions concern the error as a function of training set size, the break-even number of evaluations compared to FEM, and extrapolation to geometries outside the training range.

We expect POD to be competitive for a fixed geometry, but to stall when the hole moves, because translating features are poorly captured by a linear basis. The U-Net should overtake POD above some data size. We want to find where this crossover lies and what it costs.

## Proposed approach

**Dataset.** Generated ourselves with scikit-fem and Gmsh. Unit square plate with one hole (centre in \[0.3, 0.7\]², radius in \[0.08, 0.2\]), compressible Neo-Hookean material, plane strain, at a small (nearly linear) and a large (strongly nonlinear) applied displacement, solved with Newton and load stepping. Fields are interpolated to a common 128x128 grid with a mask. About 2,700 simulations in total, including an out-of-distribution test set and a fixed-geometry set. The generator is checked against the known stress concentration of about 3 around a small hole.

**Models.** (1) POD of the training fields with a Gaussian process from the three hole parameters to the POD coefficients. (2) A U-Net that maps a signed distance field of the geometry to the three output fields. (3) FEM on a coarser mesh as a speed and accuracy reference. A graph neural network on the FEM mesh is an optional extension only.

**Regularization.** Weight decay, early stopping, a physically valid mirror augmentation, and a masked loss with extra weight near the hole. Tuning gets a fixed budget per method, and its time is counted as cost.

**Experiments.** (1) Fixed geometry with varying load, inspired by Mendizabal et al. (2019). (2) Varying geometry with 50, 200 and 800 training simulations, at both load levels, with 3 repetitions. (3) Out-of-distribution geometries. (4) Cost analysis: Pareto plot of error against total cost and the break-even number of evaluations compared to FEM. Metrics are the relative L2 error of displacement, the error of the peak von Mises stress, the stress error near the hole, the grid interpolation error as a lower bound, and wall-clock time.
