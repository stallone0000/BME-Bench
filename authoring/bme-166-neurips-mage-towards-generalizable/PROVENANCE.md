# Private grounding

Tuan-Kiet Doan, Van-Chien Nguyen, Trung-Hieu Tran, Quang-Hung Pham, Ngoc-Son Vu, Huy Phan, Phi Le Nguyen, Duc-Han Le, Nikola Simidjievski and Van-Tam Nguyen. “MAGE: Towards Generalizable Multi-timescale EEG Representations.” 40th Conference on Neural Information Processing Systems (NeurIPS 2026). arXiv:2611.09928v2, 18 Nov 2026. https://arxiv.org/pdf/2611.09928v2.pdf . No DOI in seed.

Official https://github.com/kietdoan/mage at 7afdd50935b5953bf15ba3af02f1f3988bd86154 (checked against local HEAD). Local read-only source links paper.pdf, paper.txt, upstream-repo. No separate license file or attribution header found in this snapshot. Retain provenance privately for review before external redistribution.

|Paper | Official implementation |
|---|---|
|§3.1 (1), §4.1, App B | downstream/backbones/mage.py:689–886 PatchEmbedding, MultiScalePatchEmbedding. Three 1D convolutions with GroupNorm/GELU and linear/LN plus forward-normalized rFFT magnitude projection, learned electrode and scale offsets. pretrain/modelling_pretraining.py:1230–1444 has the training counterparts.|
|§3.2 (2)–(3), D.7 | downstream/backbones/mage.py:8–684 rotary functions, FullAttention, AttentionLayer, MAGETimeBlock, MAGEChannelBlock and ChannelTimeMAGEEncoder[Layer]. Temporal then spatial residuals and pointwise FFN. Use actual head-width scaling, normalization and residual ordering from code.|
|§3.3 (4), D.1 | downstream/backbones/mage.py:969–end MAGEAggregator and pretrain/engine_pretraining.py:197–356 MultiScaleAggregator. Time, magnitude and phase branches then fusion and softmax.|
|§3.4.1 (5)–(9), D.2–6 | pretrain/engine_pretraining.py:112–196 predictor, 359–465 decoder, 744–815 target/context, 866–967 alignment and reconstruction, noise, weighted losses. The objective here extends masked waveform reconstruction and alignment to telemetry loss, without redoing teacher EMA, random 70% masking or training.|
|§3.4.2 (10), App C.1 (11), §4 Tables 1–3 | downstream/modules/mage_ft.py:200–300,560–618, train_faced_multi_scale.sh, ckpts/mage.ckpt. Frozen encoder, per-sample evaluation weights with stochastic routing off. Use token alignment in place of classification heads.|
|§4.1, App B, C.2–4 | preprocessing/pretrain/prepare_pretrain.py SELECTED_CHANNELS (use code order, distinct from paper enumeration), downstream/datasets and preprocessing/downstream. 19 electrodes, 200 Hz, standardized epochs, patches 50/100/200. Paper removes edge minutes, rejects >100 µV, bandpasses 0.3–75 Hz and notches 60 Hz for pretraining. Seven subject-separated evaluation datasets cover imagery, affect, abnormal EEG, error potentials and sleep with different filtering and windows. Paper compares bAcc/kappa/wF1 or bAcc/PR/ROC. No therapy or diagnostic safety thresholds specified.|

This is a synthetic engineering extension. No clinical validation is implied. No private recordings, classification labels, corpus downloads or training required. Packet erasure, noisy projected features, acquisition invariants and fidelity limits are benchmark-specific. Use the supplied small checkpoint, not its optimizer or training metadata.

## Export record

The cleaned implementation retains the downstream backbone lines 1–684, 689–886 and 969–end. Remove the reference URL and redundant parameter-count functions, rename the system-specific identifiers, move the aggregator above the composite embedding class, and append the receiver extension. The installed class has no extra training dependencies. Extract only state keys prefixed by patch_embed., encoder. or aggregator. from the checkpoint via torch.load(weights_only=True). The export is 449 arrays in original iteration order with little-endian numeric bytes and a separate key/dtype/shape manifest. The model loads strictly. The six-layer 64-dimensional four-head configuration follows the actual checkpoint. Input length here is 800 instead of 6000. The auxiliary acquisition filter, error model, and clean-weighted absolute alignment criterion are new to this task.

| Input | SHA-256 |
|---|---|
| paper.pdf | 5d3538729508cda75fa496e41f63af53296fc1020334c77336e4f4c3e4f238c0 |
| paper.txt | bce3fa98350b834d336ee4051802faf6a1ecac4e99aade32fe7e44b618e44ba3 |
| downstream/backbones/mage.py | da794a37c759c915f54c698ed1b6bc77c614e25d9633e0e2fef3916e4602df14 |
| ckpts/mage.ckpt | cd5fbec7f106789ff32b7d7245e5c076ceba436f34a9c88dce7aa96793b3f142 |

## Round 1 extension

The upstream revision and extracted network are unchanged. The new receiver scenario models two radios with different responses. The auxiliary radio measures a loaded and time-skewed version of the waveform after smoothing, subtracts a phase-aligned running 4–16 Hz template of common-average-referenced epochs and passes the residual through the supplied patch embedder. The radio model, contact changes, predictor, synthetic cap workloads and energy tolerance are engineering choices for the benchmark. They are neither claims about a production device nor results reported in the paper. The verifier continues to use the original unfiltered input convention for the full attention encoder and weighting head. All development and validation signals are synthetic.

## Streaming repair verification

The seed, paper links and official checkout still resolve to the files and revision listed above. The repair leaves the protected backbone, acquisition model, encoder and weights unchanged. In the CPU development container, `r2/weights.py` compared each installed state key, shape, data type and byte sequence with the three selected upstream state groups mounted read-only. All 449 arrays matched, comprising 663,006 elements including buffers. Five gradient rows per patch scale were independently compared with the installed differentiable source. See `r2/model.log`.

The 12 contact periods cross the four acquisition profiles with increased posterior rhythm, sharp/slow transient and focal muscle activity respectively. The erasure geometry, random coordinate selection, packet precision distribution and stress limits are benchmark choices. The per-period guard scores the same five reconstruction and alignment errors as the recording and pooled checks. No clinical validation or diagnostic operating point is inferred from this experiment.

## Iterative hardening from the solved Round 1 release

The evolution index here is the archived task suffix, independent of the old repair-review numbering. The upstream revision, exported modules, checkpoint and public receiver signature are unchanged. The six-layer frozen attention path still grades unfiltered waveforms with the clean-input aggregation weights. The new active return in the 7–14 Hz range, loading-dependent cancellation, adaptive inverse-hyperbolic-sine compression, high-precision circular-buffer disorder and longitudinal bipolar derivative cost are synthetic acquisition and telemetry extensions. They are benchmark design decisions. They carry no diagnostic or therapeutic claim. The local checkout and the new byte comparison are recorded in round-2/weights.log and A-REPORT.md. The development workload extends the previous blind verifier. The independent held-out copy uses fresh seeds.
