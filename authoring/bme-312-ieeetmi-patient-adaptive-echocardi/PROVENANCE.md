# Private source map

Wessel L. van Nierop, Oisín Nolan, Tristan S.W. Stevens and Ruud J.G. van Sloun, “Patient-Adaptive Echocardiography using Cognitive Ultrasound,” IEEE Transactions on Medical Imaging, 2026. DOI 10.1109/TMI.2026.3691009. Full text read from paper.txt (paper.pdf, https://arxiv.org/pdf/2508.08782.pdf, v2, 4 May 2026). Seed venue/year and DOI used for the journal citation.

https://github.com/tue-bmd/ulsa at 5f57aba668eb34054b8ced817c666b7d18a51ca2, checked with git rev-parse on the read-only prefetched checkout. No top-level license or notices in the extracted functions found. Keep attribution here for internal use and review permissions before external distribution.

| Paper | Checkout | Adaptation |
|---|---|---|
| I, IV-A.4, Table I | ulsa/transmit_time.py max_fps | Pulse budget only, time of flight, no wall-time scoring |
| II-A (1–2), III, Fig. 2, Algorithm 1 lines 1–4 and 18–26 | ulsa/active_sampling_temporal.py, ulsa/agent.py AgentState, recover, beliefs_to_recovered_frame, hard_projection, ulsa/buffer.py FrameBuffer and fifo_shift | agent.py, buffer.py, causal three-frame FIFO and next-mask feedback, mean readout and explicit mask projection including dark measured pixels |
| II-B (3–7), III-A (8–9), Algorithm 1 lines 5–18 | ulsa/agent.py setup_agent.posterior_sample, configs/echonet_3_frames.yaml, models/train_diffusion.py | Preserve prior conditioned on time history, masked likelihood, warm start and image particles. Replace external zea diffusion training, checkpoint and reverse network steps with a patient-specific deformable prior and regularized inference. No claim of reproducing the neural sampler. |
| III-B (10–14), Algorithm 1 lines 20–26 | ulsa/entropy.py pairwise_pixel_gaussian_error and pixelwise_entropy, ulsa/selection.py GreedyVariance.sample and DownstreamTaskSelection.sample, ulsa/agent.py action_selection_wrapper | entropy.py NumPy backend, selection.py variance reduction and constrained batch optimization replacing the greedy loop. The original default selector delegates to zea. Here the local entropy implementation feeds the action callback directly. |
| IV-A, IV-B, IV-C, V | benchmarking_scripts/eval_echonet_dynamic.py, ulsa/metrics.py, ulsa/active_sampling_temporal_3d.py | Adopt 2D polar retrospective column masking and squared distortion, extend with detail, temporal, local and acquisition losses. No 3D planes, channel beamforming, segmentation network or patient data. |

The paper compares rolling equispaced and random sampling at 7/14/28 of 112, evaluates PSNR, LPIPS, LV Dice, fundamental and harmonic gCNR and 3D elevation sampling at 3/6/12 of 48. It notes that overlapping beamforming breaks the simple mask model. This benchmark stays in the independently focused, beamformed image domain. Simulated pulse cap, coverage and projection are engineering invariants only. This is neither a clinical safety test nor a claim of diagnostic performance.

## Round 1 extension

Rechecked the pinned upstream checkout. The unmodified FIFO, entropy module, AgentState, recover and belief aggregation still implement the temporal experiment. The checkout's reconstruction wrapper makes hard projection optional (ulsa/agent.py, lines 663–691). In this task the scanner applies it to the calibrated receive subset. Both receive paths enter the same rolling measurement and mask buffers. Ordered assignment to simulated receive paths, the drift and clutter process, the clean target, the fast-line restoration score, the coverage regret and the rolling refresh measure are benchmark extensions. They describe an engineering simulation without claims about a particular commercial scanner or patient outcomes.
