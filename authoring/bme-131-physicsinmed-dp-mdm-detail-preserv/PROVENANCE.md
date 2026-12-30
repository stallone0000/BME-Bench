# Private grounding

Mengxiao Geng, Jiahao Zhu, Ran Hong, Qiqing Liu, Dong Liang and Qiegen Liu. “DP-MDM: detail-preserving MR reconstruction via multiple diffusion models.” Physics in Medicine & Biology 70(11), 115004 (22 May 2025). DOI [10.1088/1361-6560/add83a](https://doi.org/10.1088/1361-6560/add83a). [Journal issue](https://iopscience.iop.org/issue/0031-9155/70/11) and [PubMed 40359963](https://pubmed.ncbi.nlm.nih.gov/40359963/) identify the final article. The linked [full manuscript](https://arxiv.org/pdf/2405.05763.pdf) lists Xiaolin Zhu in position three, unlike the journal and repository. Section and equation numbers below follow that supplied eleven-page manuscript, read via paper.txt.

[Official repository](https://github.com/yqx7150/dp-mdm) cited in IV.A, checked out at e0e75f339a18a28b091567a19b4bd4ad9fdbd533 (git rev-parse HEAD). All three prefetched materials are symlinks. Readme.md states “The code and the algorithm are for non-commercial use only.” Copyright 2025, School of Information Engineering, Nanchang University. Retain the use limitation and anonymous Apache notice on adaptations. Review rights and attribution before external redistribution.

| Manuscript | Code at pinned commit | Relationship |
|---|---|---|
| II.A (1–2), III.C (10) | sampling.py:493–562 and SAKE.py:14–29 | Binary frequency acquisition per complex coil, additive Gaussian noise, regularized inversion, FFT. The helper inverse lacks the undo shift for complex phase. |
| II.B (3–4), III.B (9) | sde_lib.py:71–109,207–254, losses.py:55–102, models/ncsnpp.py, configs/ve/SIAT_kdata_ncsnpp_test.py | Forward perturbations, score matching and reverse VE dynamics. PCsampling_demo_DPMDM.py:49–108 binds three checkpoints, reverse predictor and Langevin corrector. |
| III.A–B (5–8), III.D (17–18), Figs 1–2,5 | datasets.py:36–108, sampling.py:70–78,509–524,542–562,695–700,778–783 | Weighted full spectrum and two windowed detail distributions. Entropy is explanatory, no entropy optimizer in sampler. Eq. 8 describes a central disk, while the text calls for retaining high frequencies. Use its complement as active detail support. Repo loads external square masks. |
| III.C (11–14), III.E Alg. 1, Figs 3–4 | sampling.py:240–254,261–278,306–394,405–425,625–875 | Stagewise masked replacement, reverse update, annealed correction. Use deterministic means. Follow paper cascade, avoiding stale second-stage input at lines 735–737,771. |
| III.C (15–16), Alg. 1 steps 6,9 | sampling.py:647–653,682–689,729–730,765–771,813–814,855–874 and SAKE.py:31–63,112–159 | Demo uses hard acquired-sample replacement and structured low-rank coil projection between stages. Noisy data motivate the paper's soft consistency. |
| IV.A–C, Tables I–III, V Tables IV–V, VI | PCsampling_demo_DPMDM.py, sampling.py:476 onward, SAKE.py | T1, T2 and public MRI, 8/12/20 coils, Poisson/random/uniform, R=6–15, PSNR/SSIM and ROI comparisons. Three models and cascade preferred, modest differences across window sizes. Default N=1000 M=1, sigma 0.01–378, long sampling time noted. No clinical decision rule or numeric safety guarantee. |

## Fit decision

The training dataset, checkpoint files and external masks are absent. The actual Fourier, structured patch, weighting, score integration and data fusion operators are present and accept small arrays with layout and backend adaptations. The benchmark targets inference with scan-conditioned analytic scores, synthetic multi-coil phantoms and a compressed schedule. It does not require replicating the training run or journal quality numbers. Shot errors and robustness tests extend the measurement model and are benchmark-specific.

## Shipped inference path

* `environment/physics.py` extracts SAKE.py lines 14–63, removing notebook dependencies and restoring the inverse frequency shift. `environment/SAKE.py:project` preserves the Fortran-order lift, rank truncation and normalized fold of the same file's sake routine. Use NumPy economy SVD with Vh on a reference patch for initialization in place of the upstream unconjugated V.T on all unobserved bins.
* `environment/sampling.py` retains sampling.py lines 70–78, protecting zero weights before division. Its pc_mean adapts the discrete VE mean and annealed Langevin mean in sampling.py:240–278,360–393 and sde_lib.py:102–108,246–254. The score is a weighted conditional denoising residual divided by variance, without a stochastic innovation. The weight also modulates score confidence. The conditional estimates come from scan-specific phase fitting and three scales of spatial regularization.
* `environment/engine.py` specializes sampling.py:get_pc_sampler for dynamic shapes, complex arrays, 25 levels, one correction, three sequential windows, and known sensitivity encoding. A receiver extension handles shot-dependent phase and estimates the samplewise confidence for both consistency updates. `solution/solve.sh` installs only the two editable implementations. The frozen integrations remain on the execution path. The test suite creates data with its own DFT and evaluates without importing either candidate module.

## Repair grounding

Rechecked the linked manuscript, the pinned git HEAD, the overlap operators in SAKE.py, and the predictor, data consistency and subband handoff in sampling.py. The repair keeps the integration path and its fixed hashes unchanged. The per-coil confidence adaptation in solution/SAKE.inc generalizes the measured-sample weight in III.C (15–16) to unequal noise. The smooth phase regularizer and the edge-dependent magnitude estimator in solution/sampling.inc are scan-conditioned engineering choices for the three score inputs of Algorithm 1. The extra sparse-motion and sparse-interference acquisitions extend the undersampling comparisons of IV.B with independent segment errors and receiver contamination. These extensions and the grading thresholds are benchmark choices.

## Multi-echo extension for Round 1

The current engine still uses the pinned repository's patch lift, SVD
calibration, fold, complex FFT pair, weighted reverse update and explicit
acquired-sample fusion. I rechecked the checkout at the recorded HEAD,
including the patch traversal in SAKE.py and the data-consistency and
corrector transitions in sampling.py. Each of four echoes traverses all
25 levels and three bands with both means. A synchronized image snapshot
precedes the four proposals. A synchronized proposal snapshot precedes
the four receiver updates. The public extension prefixes, physics.py and
all protected numerical kernels retain their previous bytes.

The chemical-shift encoded gradient echo signal, common effective decay,
off-resonance, affine readout drift and the multiple acquisition protocols
are synthetic benchmark additions to the measurement model. They are
not claims about the paper's experiments. Time is relative to an in-phase
echo. The private reference uses the signed sum and difference of species,
a smooth endpoint phase fit, local regularization of decay and amplitude,
and robust joint estimation of shot trajectories. This replaces the
single-image regularizers described in the earlier sections. It still
uses the fixed scanner to encode, update, fuse and decode all images.

## Relative phase repair

Revalidated the eleven-page text against a fresh PDF extraction and the
repository origin and HEAD against the seed. The frozen per-coil transform,
overlap operators and cascaded means remain unchanged. The new
`Chemical.resolve_turn` in solution/sampling.inc operates on the synchronized
conditional images entering the prior of the adapted III.E Algorithm 1.
It scores whole turns by the two intermediate complex residuals after
fitting a physically bounded species difference, with a tissue-weighted
penalty for field excess. This chemical-shift model and branch decision
belong to the benchmark extension. Neither comes from the paper.

The final fit bounds the dimensionless in-phase log loss by the
physical rate interval multiplied by the elapsed echo time. This
includes zero decay. As with the species model, this is specific to
the synthetic multi-echo extension.

## Multi-candidate 2D phase unwrapping repair

The wrapped-phase counterexamples (146 Hz sinusoidal off-resonance across
smaller grids, ±8.34 rad phase swing at echo 3) exposed a limitation in
the earlier linear-ramp initializer in `solution/sampling.inc`, which
could introduce spatially inconsistent 2π tears on nonlinear phase maps
that a single global turn offset could not repair. `solution/sampling.inc`
now replaces the single linear-ramp initializer with deterministic
multi-candidate phase estimation: weighted Chebyshev gradient unwrapping,
pixelwise four-echo multi-turn selection with confidence-weighted smoothing,
quality-guided 2D maximum-spanning-tree unwrapping (`_unwrap2d`), and
independent echo-3 gradient unwrapping, ranked against measured inlier
k-space residuals using the shipped `fft2c` operator and active shot
alignment, plus a step-4 recheck and coupled-divergence guard. All frozen
upstream operators (`physics.py`, `SAKE.py:project`, `sampling.py:pc_mean`,
`engine.py`) and all 11 public handoff files remain byte-identical.
