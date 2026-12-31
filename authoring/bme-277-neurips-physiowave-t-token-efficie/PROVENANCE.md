# Private grounding

Yanlong Chen, Simone Benatti, Luca Benini, Cuntai Guan, and Yawei Li. **PhysioWave-T: Token-Efficient Wavelet Foundation Models for Biosignals**. arXiv:2611.08969v2 [cs.AI], 23 November 2026. https://arxiv.org/pdf/2611.08969.pdf. No DOI supplied. The seed venue is NeurIPS (2026). The supplied full text has an IEEE Transactions on Pattern Analysis and Machine Intelligence running header and upstream CITATION.cff identifies the work as an arXiv preprint. Neither establishes NeurIPS publication for this title. Reference [2] is a different work.

Official https://github.com/foreverblue816/physiowave at 3c8711fc422e55cdc8f6ec290f1dcb02aa3974de (local HEAD verified). Preserve the accompanying MIT notice in UPSTREAM-LICENSE with the distribution, outside the anonymous solver view. The three prefetched resources are links.

| Paper | Source and benchmark relation |
|---|---|
| §§3.1, 3.4 (1),(12), Fig 1 | physiowave/eeg_c1/routes.py and model.py WaveletFrontend, MultiRouteEEGPretrainer.patchify. Preserve physical half-second patches, channel-major order, 4 s EEG at 256/512 Hz. Use stable electrode rows within session, no learned identity or backbone. |
| §3.2 (2)–(8), Figs 2–3 | wavelet_modules.py AdaptiveWaveletSelector, SoftGateWaveletDecomp, MultiHeadGate and CrossScaleCAFFN. Retain scale-major full-rate details then approximation. Use a fixed undecimated analysis bank to avoid fitting analysis/attention weights. |
| §3.3 (9)–(11), §§5.6,6.3 | wavelet_modules.py ScaleFold._block_stats, _alpha, _synthesise and forward. Extract dynamic inference path with frozen nonuniform predictor and three-tap filters. Score folded patches from both restored and clean EEG. |
| §4.1 (13), Figs 4–5 | physiowave/eeg_c1/model.py apply_patch_mask_to_signal, patchify, normalize_patches, forward lines 674–753, masked losses lines 879–885. Extract masking and normalization code. Independent clean and zero-masked views. Replace training losses with held-out waveform and normalized representation errors. Mask by acquisition faults instead of 70% spectral selection. |
| §§4.3,5.5 (14)–(15), Fig 7 | physiowave/fusion/model.py RALFCore, fusion/train.py under physiowave. Adapt corruption supervision and unavailable-input masks to per-electrode patch reliability. No multimodal classifier. |
| §§5.1–5.6,6.1–6.3,7 | Subject-disjoint EEG transfer, ECG and EMG transfer, wearable modality corruption, electrode dropout, spatial conduction and sleep scale allocation motivate changing routes, rhythms, and contact quality. No clinical intervention criterion. The paper calls corruption synthetic and prospective validation future work. |

This is an offline inverse problem on phantoms, with no inference of patient diagnoses or reproduction of reported clinical results. The trainable 16–26 GB pretraining runs are outside scope. The small dynamic front end and dual reconstruction objective have no checkpoint dependency.

## Reuse trail

The private extract.py script reads the two source modules through the repository symlink. The generated prefix uses wavelet_modules.py lines 662–689, 701–703, 718, 760–761, 770–781 and 823–824 with a replacement constructor and analysis adapter. It also extracts the three functions from physiowave/eeg_c1/model.py via the syntax tree. Running the extraction script and comparing stdout to environment/frontend.py verifies the anonymous starter exactly. The frozen predictor uses prescribed weights, not a trained checkpoint. The source's dual objective is implemented here as two measurements on a single physical waveform to prevent incompatible views. The acquisition timing, contact error target, lead field simulator and all solver thresholds are benchmark additions.
