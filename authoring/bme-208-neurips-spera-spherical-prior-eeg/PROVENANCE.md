# Private source record

Minsu Kim, Ye-Sung Kim, Hyeseong Jeon, Wooseok Hyung, Joshua Lee, Chang-Hwan Im. “SPERA: Spherical Prior EEG Foundation Model with Geometry- and Frequency-Aware Latent Prediction.” 40th Conference on Neural Information Processing Systems (NeurIPS 2026). arXiv:2610.10571v2, 3 November 2026. https://arxiv.org/pdf/2610.10571v2.pdf (no DOI in seed).
Official source https://github.com/sees4321/spera_eeg at 8fcefeda3d5021148376ac82599f6219a6f5f732 verified with git rev-parse. See paper.pdf, paper.txt and upstream-repo links.

## Source and operator map

* §3 opening, §3.1 Fig 1, Eq 1, §4.1 and Appendix C.1 Table 7 correspond to spera/encoder.py EEGEncoder.extract_patches_view, embed_from_indices, forward_eeg, spera/layers.py TimePatchEmbed, spera/masking.py spatial_masking and target_masking, spera/pretrain/utils.py encode_teacher_targets, spera/predictor.py CrossAttentionPredictor and spera/pretrain/trainer.py lines 380–436. We retain the dense teacher, normalized target selection and latent L1 criterion. Predicting the masked region from incomplete, noisy bipolar acquisitions replaces the trained student. Contiguous time and local scalp masks use known positions. Targets are channel-major here, unlike mask_to_packed_indices.
* §3.2 and §4.5 Tables 3–4 correspond to spera/encoder.py DividedSpatiotemporalBlock and FullAttentionBlock, spera/layers.py MultiheadSelfAttentionRoPE, apply_rope and SwiGLU. Use three divided blocks then one joint block at reduced width. See spera/config.py EEGModelConfig and configs/model/spera_tiny_18m.json. No weights or training needed, following the offline path in quickstart.py.
* §3.3 Eqs 2–4 and Appendix F.2–4 Eqs 7–8 correspond to spera/spatial.py CoordMLPEmbedding, PairwiseLegendreBias, LegendreAnchor and the post-rotation Q/K additions in spera/layers.py. We use Table 25's nonconstant coefficients for the frozen pair bias, deterministic nonzero anchor weights and reuse the same polynomial operator with separate coefficients for phantom lead fields.
* §3.4 Eqs 5–6 correspond to spera/rsreg.py compute_logspec_view, relational_kl_loss, compute_rsreg_sum and the loss combination in spera/pretrain/trainer.py. We retain the spectral view and off-diagonal row KL, predicting the distribution directly and gating the losses separately. No learned projection, EMA updates or pretraining.
* §4.1–4.3, Appendix D benchmark nine fixed-window downstream datasets under LP/LPFT, including sleep, MI, TUAB and TUEV. Appendix H.1–2 uses Gaussian and projected ocular contamination. We adapt these stressors and montage heterogeneity to synthetic scalp data. §5 and Appendix F.5 limit interpretation to surface recordings. No diagnostic use, human recordings, long-horizon validation, or downstream accuracy claim. Oscillator dynamics, switching leads, contact faults and uncertainty propagation are benchmark extensions.
* Vendored subset in environment/eeg uses the encoder, self-attention layers, spatial module, model config, spectral view and teacher selection above. Training-only dependencies, identifying references and unused persistence paths removed.

## Distribution

PolyForm Noncommercial 1.0.0. Required Notice: Copyright (c) 2026 Minsu Kim
Provide UPSTREAM-LICENSE.txt (full terms including the required notice) to every recipient together with any copy of the adapted software, outside the blind solver workspace. Keep the task and companion together for noncommercial research. The anonymized directory alone is not a distribution bundle.
