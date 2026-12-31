# Private source record

Wenchao Yang, Weidong Yan, Wenkang Liu, Yulan Ma and Yang Li. **THD-BAR: Topology Hierarchical Derived Brain Autoregressive Modeling for EEG Generic Representations**. 39th Conference on Neural Information Processing Systems (NeurIPS), 2025.
[Proceedings PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/dcf75ae771b21d642c98ce056e745ae7-Paper-Conference.pdf). No DOI in seed.
[Official repository](https://github.com/thdbar/thd-bar) at a7d86eb307b7f8f1df1884a31910b27e68effdfb, verified by git rev-parse. Local paper.pdf, paper.txt and upstream-repo are symlinks to the read-only prefetch. No standalone license or copyright header found in the two source modules.

| Full text | Source relative to upstream root | Scope |
|---|---|---|
| §2.1, Appendix D Fig. 9 | model/standard_1020_chorder.py, standard_1020, ms_ch_lst, flatten_from_dimension, cat_lst_to_2dim, ms_ch_dict | Five exact partitions including the 90 leaves. No montage imputation by zeros. |
| §2.2 Eqs. 1–2, Fig. 3, Algorithms 1 and 2 | model/norm_ms_quantizer.py, NormMSVectorQuantizer.forward, group_chans_by_mean, expand_chans_by_copy, Phi | Shared vector lookup, residual grouping and expansion, scale refinement and summation. Adapt the hard encoder to noisy inverse inference. Use expected embeddings, center-tap channelwise refinement and a calibrated linear synthesis bank for dequantization. |
| §2.2 Eq. 3, §3.2, §4 Figs. 7–8, App. G Figs. 10–11 | dataset4BAR_mix.py __getitem__, model/model_msvq_wo_ema.py encode, decode, forward, mean_pcc | 200 Hz, nonoverlapping 200-point temporal patches, waveform, spectral and topographic evaluation. Here spectral targets are calibrated quadrature amplitudes. |
| §2.3 Eqs. 4–5, Fig. 4, §4.2 Figs. 5–6 | model/standard_1020_chorder.py generate_ms_spatial_mask, gen_stair_scale_mask, dataset4BAR_mix.py gpt_mask, model/model_GPT4BAR_mix.py CausalSelfAttention.forward | Earlier time and earlier scale context. Replace shifted training mask by an unshifted streaming boundary and explicit conditional probability tables. |
| §2.4 Eq. 6, §§3–4 Tables 1–3, Apps. B–F | train_thvq.py, train_pretrain_BAR.py, train_instruction_BAR.py, downstream_dataset4BAR.py | Context only. Original 17-dataset pretraining, ten datasets covering emotion, motor imagery, workload, sleep and epilepsy, balanced accuracy and instruction tuning are outside the benchmark. |

Appendix H identifies artifact handling and signal reconstruction as extensions. No clinical operating limit or device safety claim in the paper. This task extends its inference operators with a specified synthetic signal and sensor law, dropout and causal uncertainty estimation. It does not reproduce the 8-L40 training experiment, depend on patient data or claim clinical validation.

## Extraction audit

The public cap source is derived from lines 1–119 of model/standard_1020_chorder.py. The retained quantizer pieces are the Phi convolution at lines 31–39, the class declaration at 79 and the channel reduction and expansion methods at 189–259 of model/norm_ms_quantizer.py. Imports, whitespace and inactive print statements were cleaned. Lines 260 onward supplied the multiscale synthesis design. The decoder substitutes batch expectations for integer embedding lookup. In particular, the experiment does not use the original encoder training, normalization, straight-through gradients or learned language model. The hidden generator also calls this calibrated decoder on one-hot rows to generate electrode voltages. The source's stair mask uses shifted input blocks. Here the same causal support is specified directly as a generative law with parent dependence, clocked by complete packets.

Local source fingerprints (SHA-256)

```
426f2825a6c304eed6845b15dbb8e7362ce261d4735f31b836763582080fe153  paper.pdf
398ddc087902a0023af25d5e1e0e393a5cfbfaef5a50019e56212a5681e62e0b  paper.txt
1416d83ae7c733f4569d3375663268e49b320c6c958516f3e5a577de7f9572d9  upstream-repo/model/norm_ms_quantizer.py
26ee1a48579fe3328af501b192e73192fe4e649057599bc83df6cf56bf612790  upstream-repo/model/standard_1020_chorder.py
```

## Round 1 extension

The 90-channel source partitions, 200-sample clock, quantizer prefix, Phi weights, regional reduction and per-node codebook semantics are unchanged. The scorer uses a vectorized index selection for channel expansion. Private one-hot decode and direct conditional squared-loss checks are in `r1/crosscheck.py`. The reference traces, continuous hidden contact couplings, interruptions, impulse contamination, mixture inference, split conditional Brier losses and device acceptance limits are synthetic benchmark extensions. They do not come from the source study or any patient population.
