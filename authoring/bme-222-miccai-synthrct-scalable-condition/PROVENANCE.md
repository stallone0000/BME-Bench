# Private provenance

Tomas Guija-Valiente, Blanca Rodriguez-Gonzalez and Norberto Malpica, “SynthRCT: Scalable Conditional Deformation Synthesis for Synthetic Repeat CT Generation,” arXiv:2609.08627v1, 8 September 2026. The supplied preprint, p. 1, identifies the revised paper as accepted at MIART Workshop at MICCAI 2026. The upstream citation lists Medical Image Computing and Computer Assisted Intervention – MICCAI 2026 Workshops and Challenges, LNCS 17274, author order Guija-Valiente, Malpica, Rodriguez-Gonzalez. No DOI supplied.
https://arxiv.org/pdf/2609.08627.pdf
https://github.com/tomasguija/synthrct
HEAD verified as 8113758ecc2e00982dd3aeadb9673432881d5669. All paths below refer to src/rctsynth/ at that revision. The three local links point directly into the prefetch. Full preprint read through p. 11.

| Paper | Upstream implementation | Scope |
|---|---|---|
| §2.1 Eq 1, Fig 1 | models/modules.py ConvPriorEncoder, ConvPosteriorEncoder and models/registration_vae.py encode_prior, encode_posterior, _reparameterize | Condition codes given, no training or random inference |
| §2.1 Eq 3 | models/registration_vae.py _apply_film, _decode_slab_features, decode_raw_slab and utils/spatial.py decode_full_volume_with_refiner | Deterministic phantom substitutes noisy decoder outputs, shared code across slabs |
| §2.1 Eqs 4–5 | models/registration_vae.py _build_svf_canvas and _refine_grouped_svf, _make_svf_refiner | Extracted pair canvas and residual merge, extended to numerical corrections and calibration |
| §2.1 Eqs 2,6 | spatial/transform.py SpatialTransform.forward and integrate_svf, utils/spatial.py _sliding_slab_starts and decode_full_volume_with_refiner | Real full-domain integration and pullback after crop. Restrict to half overlap, since the original loop can leave gaps at larger strides |
| §2.2 Eqs 7–10 | training/lightning_module.py compute_loss, _kl_weight, training/losses.py kl_divergence_gaussians and kl_divergence, models/slab_stitching.py | Training-only paired image supervision and KL warm-up excluded |
| §3.1–3.2 | data/preprocess_ct.py, evaluation/registration_accuracy.py lncc_torch, rmse_torch | Original 10 subjects × 10 phases, 75 trajectories, 1.5 mm isotropic 207×256×256, 48-slice half-overlap, 32D latent. Reduced synthetic fields, image RMSE and positive Jacobians. No original patient data |
| §3.3 Table 1, §3.4 Figs 3–4 | utils/inference.py decode_latent, run_random_samples and utils/latent.py | Physical landmark configurations and code traversal motivate held-out phase evaluation. No upstream distribution scorer assumed |

Local numerical extensions and synthetic noise are benchmark choices. The study did not establish treatment safety or prescribe numerical safety cutoffs. No clinical use. Upstream spatial transformer credits https://github.com/voxelmorph/voxelmorph/blob/master/voxelmorph/torch/layers.py . Keep original licensing with the benchmark distribution.
