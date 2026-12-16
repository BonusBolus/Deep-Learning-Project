# Step-by-step plan: N-body GNN project

We have eight steps. Steps 1 to 3 come first because everything else depends on them: no data means no model, and no working model means no experiments. Start writing the report early, don't leave it for the end.

Experiment IDs (E1 to E13) refer to the experiment table in the project plan doc.

## 1. Freeze the scope (one group meeting)

**In short:** agree on what we will build and who does what, so nobody works on the wrong thing.

- Settle the open decisions: training N, test N, dt, framework.
- Agree on the Must list and assign owners.
- *Done when:* the decisions are written down and the report's todo values are filled in.

## 2. Data (E1)

**In short:** REBOUND is our "perfect" simulator that produces the correct answers the network learns from. We pick a time step that keeps energy constant, then make separate sets for training (few bodies), validation (a few more) and testing (many more, to see if the network handles systems it has never seen).

- Run the dt and window-length pilot on REBOUND conservation drift.
- Generate the training set (small N), the validation set (one N above training) and test sets (up to N = 10 to 20), split by trajectory.
- Generate perturbed copies for the test set only, at 1e-4 as already in the code.
- Write a PyTorch Dataset that returns windows of M+1 states plus normalisation statistics from the training set.
- *Done when:* the datasets are in `data/`, the loader has a unit test, and one batch can be plotted with `NBodyPlotter`.

## 3. Baseline model and evaluation (E2)

**In short:** every body is a dot and every pair is a line between dots. The network learns what each pair does to each other and adds that up per body, to predict where everything is one moment later. It must beat two "dumb" methods: moving in a straight line, and a cheap rough simulator.

- Implement Eqs. (1) to (3) in PyTorch with dense pairwise tensors (N times N), which is simple and fast for N up to 20 without a graph library.
- Train with the one-step loss L1.
- Write one evaluation module, shared by all variants: position MSE over the rollout, relative energy drift, momentum drift, angular momentum drift, and time until the error passes a threshold.
- Add the two reference baselines: constant-velocity extrapolation and a coarse leapfrog step.
- *Done when:* the baseline beats constant velocity on one-step error, and rollout plots exist for N = 3.

## 4. Rollout training

**In short:** a model that is good at one step can still drift away after 100 steps, because small mistakes stack up. So during training we let it run several steps on its own predictions and punish the error at every step, starting short and making it longer, like levels in a game.

- Add the multi-step loss with a curriculum on M, input noise and gradient clipping.
- *Done when:* rollout error at 100 steps is clearly lower than with one-step training.

## 5. Physics variants (E3 to E5, E8)

**In short:** we add physics rules to the model. Version (b) forces Newton's third law (every push gets an equal push back), version (c) gets a penalty when energy or momentum changes, and (d) does both. We also check if letting a body send a message to itself helps.

- Antisymmetric forces with the velocity update, then the conservation penalty, then the combination.
- Self-loops on vs off on the best variant.
- *Done when:* all variants are trained with the same seeds and settings, and their results are in one table.

## 6. Main experiments (E6, E7, E9)

**In short:** the real tests. Does the model still work on bigger systems? If we start two runs almost the same, do they drift apart as fast as in REBOUND? And do the physics rules help more when we have less data?

- N sweep on the test sets, with every metric plotted against N.
- Perturbation test: growth of the distance between perturbed and unperturbed rollouts, model vs REBOUND.
- Training-set size sweep for (a) vs (c).
- *Done when:* every figure for the results section exists.

## 7. Extensions if time allows (E10 to E13)

**In short:** bonus work. First a model that learns the energy between two bodies and calculates the forces from it, so energy conservation is built in. Then other extras only if there is time left.

- Hamiltonian GNN first, because the supervisor singled it out and it reuses the pair network.
- Then the Neural ODE, the GRU decoder and the speed comparison.

## 8. Report

**In short:** write down what we did and found, and explain every symbol clearly, because the supervisor asked for that. Start early, don't leave it for the end.

- Methods: define x_i, p_i, v_i, r_ij, the antisymmetrised forces and every loss term.
- Results, discussion, limitations, and the requirements checklist.
- *Done when:* all the fixes from the report checklist are made and every figure is referenced in the text.
