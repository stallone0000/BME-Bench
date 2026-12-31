# Grounding record

Ziyang Yu, Wenbing Huang and Yang Liu. “Unified Biomolecular Trajectory Generation via Pretrained Variational Bridge.” ICLR 2026. arXiv 2602.07588v2 (27 February 2026), https://arxiv.org/pdf/2602.07588v2.pdf. No DOI in seed. Official https://github.com/yaledeus/pvb at c08e5e3cd49d45c6d748387e78224843bd356f50 (HEAD checked locally). The linked PDF, extraction and source tree are prefetched assets. UPSTREAM-LICENSE is the accompanying original MIT notice for the local benchmark. Keep it with any redistribution.

| Paper | Source and role |
|---|---|
| §3.1, §3.2 Eq 1–2,7, Appendix B.1, C.1–3, E.1 Eq 34 | module/model.py dyVAE.encode, _train and decode, module/graph.py construct_edges, module/torchmd_et.py. Gaussian coordinate reparameterization, topology and initial/current conditioning, with clean structure or lagged target. Use prior variance 0.5 at KL optimum, fixed Cα identities and a static ensemble of the same system instead of trained weights. |
| §3.2 Eq 3–5 | module/interpolant_matcher.py StochasticInterpolantMatcher.sample_xt and sample_conditional_flow generate observations, gamma_, expectation_on_den, velocity, denoiser_to_score and drift convert conditional predictions to the endpoint update. Copied through the singleton with a new method slot. |
| §3.2 Eq 6, Fig 2a, §4.1, E.4 | module/model.py dyVAE.inference, infer_prot.py. Final noise-free drift step adapted to variable remaining bridge time. Conditional recovery at one interior time per 100 ps lag, not unconditional free rollout. |
| §4.1, F.3 Eq 35, F.5–7 Eq 36–37 and G.3 | eval_prot.py traj_analysis, utils/geometry.py kabsch_numpy, eval_complex.py. Retain proper alignment, 10 Å contacts and 3.0/4.19 Å Cα bounds. Extend to aligned lag displacement and frame-resolved contact errors in a tetramer with separate chains. |
| §3.3 Eqs 8–12, §4.2, E.2–3 Algorithm 1 | module/model.py dyAdjMatch._train, dyVAE.realization, utils/geometry.py compute_crmsd_torch and eval_dock.py. Frozen reference, controlled rollout and backward VJP for holo refinement. Outside this protein-only task. |

The paper evaluates ATLAS, mdCATH, MISATO and docking on PDBBind. This is a synthetic conditional inverse problem using the protein branch. It adds occlusion, corruptions, random observation poses and elastic modes. It makes no claims about clinical outcomes or atomistic MD accuracy. Ethics statement concerns in silico studies only. Appendix H's training schedule is unnecessary because the pinned bridge operators are independently executable on CPU in the base image. No weights, remote datasets, or external code retrieval.

## Round 1 extensions

The pinned upstream operator now also generates the intermediate with sample_xt directly, flattened to one time per Cα before reshaping. Each chain is treated as rigid under proper rotations. The transient screw excursions, co-occurring translation artifacts, blockwise anisotropic gains, occlusions, speed-stratified displacement loss and transverse gap metric are benchmark extensions. These are simulated perturbed trajectories. The study did not supply measurements of these detector or switch distributions. The contact cutoff and alignment routine are retained. The source commit and license above still apply.

## Round 2 extensions

The anonymized prefix and Kabsch implementation remain unchanged. The hidden generator uses the pinned sample_xt prefix on the noisy encoder and clean endpoint before adding intermediate-only errors. Switching now includes both independent and paired opposite signed screw responses. A rigid fit error can include spin, so it can mimic the complete switched state. Common strain and a separate affine readout misregistration vary on independent block schedules. These acquisition processes, the tetramer kinetics, masking and the fastest-64 displacement score are benchmark simulations. They are not measurements from the upstream paper.
