# Private source and scope

Minjee Seo, Haris Ghafoor, Minju Seol, Seonaeng Cho and Kyungho Yoon. *tFUSOperator: Operator Learning for Transcranial Focused Ultrasound Digital Twins*. Workshop on Digital Twin for Healthcare at MICCAI 2026 (venue qualification from the official README, seed venue MICCAI). arXiv:2608.01839v1, 3 August 2026. https://arxiv.org/pdf/2608.01839.pdf . Seed supplies no DOI.
Official code https://github.com/cmme-lab/tfusoperator at a51acc7c6f0e2626703f02bf4137d1ce3daa30f2 (verified by git rev-parse HEAD). Prefetched PDF, text and source are symlinks. The MIT notice including the corporate copyright is retained in models/LICENSE.

## Correspondence

|Full text|Official paths and symbols|Use in this task|
|---|---|---|
|§2.1 Eq 1, §2.2|dataset.py make_patch_coords, TFUSDataset.__getitem__, models/model.py TFUSOperator.forward|Paired skull and free-field ROIs in physical xyz, position and axis. Reconstruct physical patch coordinates from metric centers instead of one-based indices.|
|§2.3 Eq 2 and Fig 1|models/model.py TFUSOperator.__init__ and forward|Frozen end-to-end forward in FieldModel, one sample per band and sector.|
|§2.3 Eqs 3–5|models/encoder.py PatchEmbed3D, CTEncoder, SinusoidalPE3D, TFUSDualEncoder._build_kv_for_modality, CoordDecoupledCrossAttention|Local 3D residual skull stem, shared coordinate-only keys, modality values, latent pooling.|
|§2.3 conditioning and Eq 6|models/conditioning.py FourierFeatures, ConditioningModule, DiTModulation and models/latent_processor.py TransformerBlock, LatentProcessor|Frequency (extra source in code), position and normalized orientation, learned gated self-attention and FFN.|
|§2.3 Eq 7|models/decoder.py TFUSDecoder.forward, CrossAttentionBlock, fold_patches_to_volume|Focal queries and the repository's intra-patch basis projection, z fastest. Removed a contradictory upstream comment about token order.|
|§3.1 and §3.2, Table 1, Fig 2|train.py build_model, utils.py CompositeCriterion, fwhm_mask, dice_score, compute_metrics|Pressure magnitude, half-maximum support, peak magnitude. Novel skull slabs and drive patterns at 250/400/500 kHz. The benchmark uses field error and delay and transmission recovery in addition to focus errors.|
|§4–5|dataset.py skull modality and held-out split in build_dataloaders|Transfer motivation only. CT-like partial volumes, no clinical MR or patient validation. No therapeutic dose limit is specified by the paper.|

## Engineering boundary

The paper uses 13 skulls, 300 placements, 56³ crops, a 384-wide 512-latent eight-block network and MATLAB simulations. The uploaded repository has no data or weights but does contain the complete configurable core. We use its native smaller patch configuration with 36 channels, 12 latents, two blocks and a residual CT stem. Private train.py and phantom.py create one compact offline parameter vector with supervised MSE on analytic attenuated and displaced Gaussian beams. The verifier does no training. The task treats this frozen surrogate as its nominal field standard. The additional local plane phase, coherent subaperture synthesis and coded hydrophone inverse problem are benchmark extensions, not claims of the paper. This is a synthetic bench calibration, without patient safety or full-wave accuracy claims. The source extraction in clean.py retains the five modules, renames identifying classes, removes top-level commentary and drops unused model helpers.

## Round 2 extension boundary

The two physical ROI registers, skull-conditioned sector envelopes, 250/400/500 kHz input bands and half-maximum comparisons retain the correspondence above. All 48 envelopes enter every coherent block and the reference feedback loop. The phased array commissioning acquisition, gauge, two-rate pad transition, optical bridge, hydrophone faults, three-step energy balance and nonlinear thermometry-based servo are benchmark-designed bench models. The synthetic drive and path parameters describe a gel phantom. No patient thermometry, biological response, treatment parameters or safety claims are inferred from this extension.
