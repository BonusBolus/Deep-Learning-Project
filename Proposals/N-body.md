# Proposal: Do learned N-body simulators conserve momentum and energy beyond their training size?

Nov 30, 2026 · @Len Versteeg

## Group, domain and task

**Group:** \[member 1\], \[member 2\], \[member 3\], \[member 4\] (up to 4, as listed on Canvas).

**Domain:** gravitational N-body dynamics (celestial mechanics). **Task:** learn the time evolution of N point masses from simulated trajectories, then roll the learned model forward and check whether total energy, linear momentum and angular momentum stay constant, especially when the model is run on more bodies than it saw in training.&#32;

## Research question

**When a neural network is trained on gravitational systems with N ≤ 4 bodies, how well does it conserve energy, linear momentum and angular momentum when rolled out on N = 5 to 16 bodies, and which machine learning architec****ture is responsible for this consistency. (P****airwise message passing, a learned Hamiltonian, a symplectic integrator)**

Hypotheses (our expectations, not results):

- H1. A plain MLP over concatenated states cannot even be applied to new N. The system is so chaotic and dependent on each other, that it will not learn the underlying mechanics.  A GNN (graph neural network) can, since it represents items (bodies in this cases) and edges (their influence), a GNN can thus represent a system better. But its energy drifts within a few hundred steps.&#32;
- H2. A GNN whose edge messages are antisymmetric (m\_ij = −m\_ji) conserves linear momentum exactly at any N by construction; energy still drifts. We force some knowledge into the GNN to lock conservation of momentum. This is Newton's third law and.&#32;
- H3. A Hamiltonian GNN (learned H = Σ\_i T\_i + Σ\_{i\<j} V\_ij, integrated with leapfrog) keeps energy error bounded at any N, because the sum over pairs transfers to new N when V\_ij is learned correctly. Here we force conservation of energy in the system. So the sum of all bodies must stay equal and is described by a single scalar: the hamiltonian. It is kinetic and potential energy.&#32;

## Dataset and data acquisition

We generate our own trajectories with a short NumPy direct-sum simulator (2D, G = 1), because no public gravity dataset splits by N the way our question needs. Values marked \* are our starting guesses, to be tuned in a pilot run.

| Choice | Setting | Why |
| --- | --- | --- |
| Integrator | Leapfrog (kick-drift-kick), fixed dt = 1e-3\* | Symplectic and time reversible: energy error stays bounded instead of drifting, so the ground truth itself conserves E, P and L. RK45 drifts in energy over long runs; we generate one RK45 set only to show this. |
| Saved step | every 10 integrator steps (Δt = 0.01\*) | Models learn a coarser step than the solver uses. |
| Accuracy check | reject a trajectory if relative energy error > 1e-5\*; re-run 5% of trajectories with REBOUND IAS15 and compare | Close encounters are where fixed-step leapfrog fails; rejecting them keeps labels clean. |
| Softening | Plummer, V\_ij = −m\_i m\_j / sqrt(r² + ε²), ε = 0.05\* | Avoids singular forces; the softened energy is the conserved quantity we measure. |
| Masses | uniform in \[0.5, 1.5\]\* | Same per-body distribution at every N. |
| Positions | uniform in a disk of radius R = sqrt(N/4)\* | Constant surface density, so pair distances look alike at every N. |
| Velocities | random, rescaled to virial ratio 2T/∣V∣ = 1; then shift to centre-of-mass frame (P = 0) | Bound systems that neither collapse nor fly apart in the time window. |
| Length | train 500 saved steps; test 1,000 saved steps | Test rollouts run twice as long as anything seen in training. |
| Noise | clean labels; noisy copies with Gaussian noise σ = 0.01, 0.05 × feature std on observed q, p (training only) | Measures robustness; test ground truth stays clean. |
| Seeds | numpy SeedSequence keyed by (split, N, index); config saved with each .npz | Splits never share initial conditions; any trajectory can be regenerated. |

| Split | N | Trajectories per N | One-step pairs |
| --- | --- | --- | --- |
| Train | 2, 3, 4 | 1,000 | 1.5 M |
| Validation | 2, 3, 4 | 100 | 150 k |
| Test in distribution | 2, 3, 4 | 200 | 600 k |
| Test out of distribution | 5, 8, 12, 16 | 200 | 800 k |

A second out-of-distribution test keeps R fixed at 1 for all N (denser systems, stronger forces), to separate "more bodies" from "different pair distances". Targets are stored two ways: analytic time derivatives (dq/dt, dp/dt) for the HNN-style models, and next states for the step-based GNNs. Thus we create edge cases with high forces, high mass close together. Target states are next state (momentum, position at t) and the change in moment en position.&#32;

**Existing work we reproduce against or follow:**

- Greydanus et al. (2019), two-body task: RK4, near-circular orbits with r in \[0.5, 1.5\], Gaussian noise on initial velocities, 50 observations per trajectory; regenerated with their public code. Our reproduction target (experiment 1).
- Battaglia et al. (2016), Interaction Networks: gravitational systems trained on 6 bodies, tested on 3, 6 and 12. Closest precedent for our N split; their simulator settings are not published, so we cannot reproduce the data exactly.
- Sanchez-Gonzalez et al. (2019), Hamiltonian Graph Networks: spring systems, not gravity (masses in \[0.1, 1\], RK4 at 0.005 s, 10,000 one-step pairs per N). We follow their protocol for comparing RK and symplectic integrators inside the model.
- Cranmer et al. (2020): 1/r and 1/r² orbital systems with 4 or 8 particles, GNN with message regularization; their simulator code is an optional second data source.

## Architectures and regularization

All models take per-body state (position q\_i, momentum p\_i, mass m\_i) and are rolled out autoregressively; all graphs are fully connected with relative displacement q\_j − q\_i and distance on the edges, so no model sees absolute position.

| Model | Output | Built-in structure | Works at new N? |
| --- | --- | --- | --- |
| MLP baseline | dq/dt, dp/dt for a fixed N | none | No (fixed input size); trained per N as a reference only |
| GNN (interaction network style) | acceleration per body | pairwise messages, sum aggregation | Yes |
| GNN + antisymmetric messages | force per body, F\_i = Σ\_j f(e\_ij), f(e\_ji) = −f(e\_ij) | Newton's third law, so momentum conserved exactly | Yes |
| HNN (Greydanus et al.) | scalar H for a fixed N | Hamiltonian flow via autograd | No; used on N = 2, 3 only |
| Hamiltonian GNN | scalar H = Σ node T(p\_i, m\_i) + Σ edge V(r\_ij, m\_i, m\_j) | Hamiltonian flow + pairwise sum | Yes |

Integrators for rollout: the same leapfrog as the data (symplectic) and RK4 (not symplectic), so we can separate the effect of the learned vector field from the effect of the integrator.

Regularization: weight decay; Gaussian noise on input states during training (noise injection, as in Sanchez-Gonzalez et al. 2020); optional soft penalty on the change of total momentum and energy over one step for the unconstrained GNN, to compare a soft constraint with a hard one. Sizes are a guess to tune: 2–3 message passing layers, 128 hidden units, Adam, learning rate 1e-3 with cosine decay.

## Planned experiments

1. **Reproduction.** Train an HNN and a baseline MLP on the two-body task and match the qualitative result of Greydanus et al. (HNN energy stays bounded, baseline drifts).
2. **Main experiment, size generalization.** Train each graph model on N ∈ {2, 3, 4}; roll out 1,000 steps on test sets with N = 2–4 (in distribution) and N = 5, 8, 12, 16 (out of distribution). Plot each error metric against N.
3. **Ablations.** Antisymmetric vs free messages; leapfrog vs RK4 at rollout; with vs without the soft conservation penalty; training noise level.
4. **Noise robustness.** Retrain on noisy data (σ = 0.01, 0.05 of the state scale) and repeat experiment 2.

Metrics, all per trajectory and averaged over test trajectories:

```latex
\Delta E(t) = \frac{|E(t) - E(0)|}{|E(0)|}, \quad \Delta P(t) = \frac{\lVert P(t) - P(0) \rVert}{\sum_i \lVert p_i(0) \rVert}, \quad \Delta L(t) = \frac{\lVert L(t) - L(0) \rVert}{\sum_i \lVert q_i(0) \times p_i(0) \rVert}
```

plus the position error against the ground truth over the first 100 steps (chaos makes long-horizon position error meaningless for N ≥ 3, so conservation is the main long-horizon measure). Every result is reported as mean ± std over 3 training seeds.

## References

- Battaglia et al. (2016). [Interaction Networks for Learning about Objects, Relations and Physics](https://ar5iv.labs.arxiv.org/html/1612.00222). NeurIPS.
- Greydanus, Dzamba, Yosinski (2019). [Hamiltonian Neural Networks](https://ar5iv.arxiv.org/html/1906.01563). NeurIPS. [Code](https://www.github.com/greydanus/hamiltonian-nn).
- Sanchez-Gonzalez et al. (2019). [Hamiltonian Graph Networks with ODE Integrators](https://ar5iv.arxiv.org/html/1909.12790). arXiv:1909.12790.
- Cranmer et al. (2020). [Discovering Symbolic Models from Deep Learning with Inductive Biases](https://ar5iv.labs.arxiv.org/html/2006.11287). NeurIPS.
- Sanchez-Gonzalez et al. (2020). Learning to Simulate Complex Physics with Graph Networks. ICML. (cited from memory, not opened)
- Rein & Liu (2012). REBOUND: an open-source multi-purpose N-body code. A&A 537, A128; Rein & Spiegel (2015), IAS15 integrator, MNRAS 446. (cited from memory, not opened)

Note for the group: the Greydanus paper states both "1000" and "200" two-body trajectories; check their code before quoting a size. Cut the hypotheses list and the second split table first if the page runs over.
