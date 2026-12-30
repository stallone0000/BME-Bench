# Private grounding

Yanshuo Chen, Zhengmian Hu, Wei Chen and Heng Huang. “Fast and scalable Wasserstein-1 neural optimal transport solver for single-cell perturbation prediction.” ISMB 2025 (seed venue and year), arXiv:2411.00614v2, 21 April 2025, pp. 1–10. https://arxiv.org/pdf/2411.00614v2.pdf . The prefetched version has placeholder journal and DOI fields. Seed DOI is empty.

Official source https://github.com/poseidonchan/w1ot at 4598d6c51636d1e1a9d04dab0aff2006ceac44ac (local HEAD verified). GPL-3.0 text preserved. Prefetched sources linked in this directory. Read-only source files below use paths relative to that checkout.

|Paper|Upstream|Use|
|---|---|---|
|Materials and methods, Fig 1, Monge and Kantorovich formulations (1–4), objective (13)|w1ot/ot.py:136–226 fit_potential_function, w1ot/models.py:8–50 LBNN|Upstream maximizes the source minus target scalar mean. We supply a deterministic dual witness for each plate so training iterations and checkpoint selection cannot affect grading.|
|1-Lipschitz neural network (9–12), linear transformations and activation, hyperparameters|w1ot/layers.py:9–39,74–93,118–129, w1ot/models.py:8–50|panel/layers.py and models.py retain the rectangular Cayley solve, cached evaluation, linear transforms, grouped descending permutation and network loop. One square hidden layer with 24 pairs followed by a unit row.|
|Non-unique transport (5), monotonicity (6), Model implementation (14–16)|w1ot/ot.py:227–357 fit_distance_function and 375–409 _transport_GAN, w1ot/models.py:53–84 DNN|panel/geometry.py adapts the inference gradient and displacement to float64 with dose broadcasting. panel/ot.py is the replacement site for fitting the nonnegative step field. No stochastic adversarial training. Eq 14 uses the raw gradient. It has norm one here. Rank preservation within each gate strengthens the collinear criterion.|
|Comparison (7–8)|w1ot/ot.py:560 onward, w1ot/models.py:88 onward|Quadratic-cost comparison only, omitted.|
|Datasets, Evaluation metrics and Results Figs 2–4|Experiments/4i.py, sciplex3-50ae.py, sciplex3-ood.py, sciplex3-1k.py under Experiments, w1ot/experiments.py:263,593,671,1024, w1ot/eval.py:10–76|Order probes, 48-feature imaging with 37 perturbations, 1000-gene and 50-latent RNA, IID and unseen-type splits, feature-mean L2, squared correlation and multiscale biased kernel discrepancy. Our extension uses synthetic 48-marker imaging with dose interpolation and held-out cell-level truth. No clinical intervention or safety limits specified in paper.|
 
The Discussion's conditional map motivates dose conditioning. Exposure mixing, binned detectors, smooth dose curves, finite-sample noise, hard constraints and scoring thresholds are benchmark additions. The paper does not claim guaranteed monotonicity of the trained network. Here the negative potential is a sum of absolute pair contrasts after rotation. Its gradient points outward, so the projection increases exactly by the applied distance. Coupling those rays with nonnegative steps saturates (4) for each clean target marginal, providing an exact model without fitting a random network.

## Round 1 extension

The same frozen network, autograd direction and distance application remain on the critical path. Each aliquot and endpoint has its own target marginal, preserving the same dual witness. The consumable reporter pool, piecewise constant exposures, first-order lag, integrated conversion, destructive aliquots, readout carry and paired barcode contamination are synthetic experimental extensions. These kinetics and accuracy limits are benchmark definitions. They do not represent a validated drug, patient intervention or claims in the paper. The online API replaces the endpoint-only driver. The task draws on the conditional transport and non-uniqueness motivation in the paper's Discussion and Eqs. 4–6 and 14–16.

## Round 2 extension

Rechecked the local upstream commit and the implementation of fit_distance_function and _transport_GAN. The same grouped neural potential, negative autograd rays and marker reconstruction define the target. Acquisition is now selective and detector baselines drift. A separate untreated aliquot provides noisy reference histograms. Source mass in the desired transport remains uniform. The hidden fluidics state, selective observation, temporally correlated resets, synthetic dose panels, two one-sided errors and performance ceilings are benchmark inventions. The extension makes no claim of validation against a real instrument or patients.
