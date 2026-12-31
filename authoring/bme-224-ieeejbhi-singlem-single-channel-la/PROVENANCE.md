# Private grounding

Jamiyan Sukhbaatar, Satoshi Imamura, Ibuki Inoue, Shoya Murakami, Kazi Mahmudul Hassan, Seungwoo Han, Ingon Chanpornpakdi and Toshihisa Tanaka, “SingLEM: Single-Channel Large EEG Model,” IEEE Journal of Biomedical and Health Informatics (IEEE JBHI), 2026, DOI 10.1109/jbhi.2026.3732223 (publication metadata from seed). Read the supplied full text of https://arxiv.org/pdf/2509.17920.pdf (v3, 7 September 2026). Local links paper.pdf, paper.txt and upstream-repo point into the prefetch cache.

Official https://github.com/ttlabtuat/singlem at verified HEAD 6db5b5af95f12b6180ffa762723a71ef06c92a4b. MIT notice retained verbatim. No additional training or downloads. SingLEM/checkpoints/singlem_downstream_excluded.pt SHA-256 cb4c1b4f4a6fae99a984b883177e09b8c2fe44ed0d4c9a0ded3928dc425584bb matched the repository manifest. Export only the numeric encoder state without archive names, dataset tags or fingerprints.

| Paper | Pinned implementation | Use here |
|---|---|---|
| III.A–B, IV.B.2 | preprocessing/build_trials/profiles/{profiles,transforms}.py, preprocess_raw and subject_transform | Offline post-filter single electrodes, 128 Hz, microvolts times 0.01. Pretraining treats excursions beyond ±100 µV as segment boundaries. Each supplied segment is already within bounds. Decoded bound is a benchmark fidelity guard. |
| III.C (1) | preprocessing/extract_features/adapters/singlem.py:140–179 | Adapt the channel-wise extractor and overlapping tokenization, 128 samples on a 96-sample grid, to simultaneous receiver alignments. |
| III.D (2) | SingLEM/model.py:36–71 BandFeat | Retain the 3/61/1 convolution stack with channel normalization, ELU and eval dropout. |
| III.D (3)–(9), III.F | SingLEM/model.py:73–133,153–202,241–278 SlidingWindow, Embedding, Sequencing | Replicated five-token neighborhoods, prepended summary, learned positions, four local blocks, 32-wide bottleneck. |
| III.D (10)–(11), III.F | SingLEM/model.py:134–152,279–321 TransformerEncoder and EEGEncoder.forward | Twelve global attention blocks and 16 coordinates per token. Both receiver views use the full frozen stack. |
| III.E (12)–(17), III.G | SingLEM/model.py:203–240 MaskedZero and 324 onward EDModel, SingLEM/checkpoints/README.md, preprocessing/extract_features/adapters/singlem.py:47–139 | Mask probability zero for inference, primary 68-dataset weights. Decoder, 50% masking, Huber losses and full training loop are not needed. (16) motivates separate 13–50 Hz fidelity, here explicitly defined via a discrete spectral projection. Upstream provides no training loss code. |
| IV.A–E, V.A–D, VI.A–C | shared/{classical,protocols,svm,training}.py, experiments/run_experiment.py, results/ | Paper evaluates concatenated features and single-electrode maps on Dreyer and WBCIC motor imagery and ATTEN cognitive tasks, strict LOSO and additional 30% adapted analysis, accuracy, macro-F1, kappa. No target fitting in the strict protocol. |

This task extends frozen inference to bounded-rate representation-preserving EEG transmission. Packet format, displaced receiver view, phantoms, numerical optimizer and thresholds are benchmark contributions. No claim of reproducing classification scores, clinical validity or streaming causality. VI.C specifically limits extrapolation to online or other clinical settings. Sensorimotor lateralization, frontal task effects and possible visual confounds in V.C and VI.B motivate varied rhythms and event envelopes.

## December 31 repair review

Rechecked the linked full text, read-only repository revision and primary checkpoint digest. Section III.B treats rejected samples as recording breaks before tokenization. In the downstream code, `preprocessing/build_trials/profiles/profiles.py:18` fixes the 128 Hz clock, 0.5–50 Hz passband and 0.01 scale. The associated `transforms.py:12–29,54–62` implements filtering, resampling, microvolt conversion and scaling. The telemetry extension applies the amplitude constraint to the **decoded** continuous segment, before either client forms tokens. The one-packet correction belongs to the transmitter. It leaves the frozen feature extractor and the clients’ shared decoder intact.

Comparison of lines 1–322 of the upstream and shipped model found a single docstring change in EEGEncoder. In the ARM64 dev image, check-export.py loaded the read-only checkpoint with weights_only=True and strict key matching. All 219 state entries (3,271,729 floats) packed in module order matched the public weights.bin byte for byte. SHA-256 was 12a4698d29a0aee3a715620c7066aeb3776d69d3a93354ef7023d460dca92f7c. See results/repair/export.log.

## Round 1

Rechecked repository HEAD and compared the first 322 model lines again. Only the anonymized docstring differs. The new intermittent digital offset, its run statistics, the six recording strata and the evaluation budget are benchmark simulations. These faults occur after normal conditioning. The scorer retains the pre-fault electrode including genuine blinks, contact events, spikes, residual muscle and readout noise. The frozen contextual extractor acts on the decoded segment exactly as before. This remains offline and does not establish diagnostic efficacy. The new slow-band and 250 ms local costs are engineering criteria, with no attribution of these thresholds to the paper.

## Round 2

Rechecked the local upstream checkout at 6db5b5af95f12b6180ffa762723a71ef06c92a4b and the full primary checkpoint digest cb4c1b4f4a6fae99a984b883177e09b8c2fe44ed0d4c9a0ded3928dc425584bb. A line comparison through the forward return (line 322) again shows only the anonymized class docstring. The private strict export check compares each byte to weights.bin. Both staggered four-token contexts use the original convolutional, local and global pathway at the upstream sample rate and amplitude scale. Each feature loss is evaluated at both possible signs of the same physical differential signal.

The interleaved digital lane calibration, unmarked reloads, polarity convention uncertainty, sparse wire format and acceptance criteria are offline engineering stressors introduced by the benchmark. Their magnitudes and frequencies are simulated, not estimates of device fault rates. The retained Butterworth conditioning, microvolt normalization, decoded amplitude bound, overlapping tokenization and upper-band residual measurement follow the grounding above. The phantom generator and parent reference are extensions of the previous independent verifier. This is an engineering test and makes no claims of clinical efficacy.
