# Grounding and source audit

Ziwei Wang, Hongbin Wang, Tianwang Jia, Xingyi He, Siyang Li and Dongrui Wu. “DBConformer: Dual-Branch Convolutional Transformer for EEG Decoding.” IEEE Journal of Biomedical and Health Informatics (IEEE JBHI), 2025 per seed, DOI 10.1109/jbhi.2025.3622725. The pinned README cites the print issue as vol. 30, no. 5, pp. 4134–4147 (2026). Full text used here is the supplied arXiv:2506.21140v2 (19 September 2025), https://arxiv.org/pdf/2506.21140.pdf, accessible via paper.txt and paper.pdf.

Official repository https://github.com/wzwvv/dbconformer at 02cf63206087045c5cd0e8fa882831102e6fd01b (verified with git rev-parse). The README declares PolyForm Noncommercial 1.0.0. The checkout has no standalone LICENSE. Retain the anonymous license notice and link in the workspace. For academic noncommercial benchmarking only. Keep this citation with internal research records.

| Paper | Pinned source | Task connection |
|---|---|---|
| III.B (1–2), IV.A.4 | utils/alg_utils.py EA and EA_online, utils/utils.py cal_score_online, utils/data_utils.py | Subject covariance and symmetric normalization on arrival. Code uses centered sample covariance, unlike unscaled second moments in the display equation. Benchmark adds a fixed diagonal load for low-rank scalp data. |
| III.C.1–2 (3–8), Fig. 2, Table II | models/DBConformer.py Conv, InterFre, Stem, PatchEmbeddingTemporal, TransformerEncoderBlock, MultiHeadAttention, DBConformer.forward | Radix 1, depthwise 63-tap filters, patch pooling, learned time positions, two pre-norm blocks and temporal mean. Preserve actual square-root embedding-width scaling. |
| III.C.3 (9–13), Fig. 3, IV.G–I | same file PatchEmbeddingSpatial.encoder, spatial_transformer, spatial_attn_pool, forward | Per-electrode 25-tap stride-5 convolution, ELU, global average and projection, learned electrode positions, attention over electrodes, tanh scoring and normalized electrode pool. Expose intermediate activations for fidelity checks. |
| III.C.4 (14–15), IV.C, IV.K | same file ClassificationHead and forward, utils/network.py backbone_net_dbconformer, DBConformer_CO.py train_target, DBConformer_LOSO.py configuration | Concatenation, ELU MLP and logits. Cross entropy used only for offline phantom checkpoint preparation. Retain width 40, spatial width 16, ten heads as implemented, depth 2. |
| IV.A–F, Tables III–VII | DBConformer_CO.py, DBConformer_CV.py, DBConformer_LOSO.py and utils/dataloader.py | Paper compares chronological 80/20, chronological 5-fold, held-out subject and cross-dataset transfer (supplement). MI and SSVEP use accuracy, seizures also AUC, weighted F1 and BCA. No dedicated CD driver assumed. Here chronological MI sessions use the 20 motor electrodes, 256 Hz, 4 s and 4–40 Hz of the OpenBMI preprocessing description. |

The online helper exists independently of the training drivers. The model factory imports a missing optional V2 file. Extract the active graph directly, replace timm initialization with torch's equivalent, drop unused ablations and the endpoint crop for exactly 1024 samples, and repair the unused mask branch by omitting it. Frozen weights are generated locally from phantoms. No patient records, upstream checkpoints, claims of clinical validation or medical safety thresholds are involved. The article describes classification experiments, not a therapy controller. Pilot injection, nuisance pickup, contact failures, the inverse problem, state checks and fidelity limits are benchmark extensions to test robustness of this signal path.

## Local derivatives

The active classes are extracted into environment/blocks.py. Its Backbone constructor fixes the active configuration. The original active forward path is adapted in environment/decoder.py, and environment/alignment.py retains the online covariance update. The read-only checkout has not been modified.

The headerless little-endian float32 model state in environment/calibration.bin was calibrated offline with train.py. Run bash train.sh here to reproduce dual7.bin from eight epochs with torch seed 1004 and phantom seed 64123. The first 96 phantom subjects train the network and the final eight monitor behavior. Epoch 7 is zero-indexed. No evaluation subject or paper performance target is used. The supplied binary contains no metadata, source files or patient records.

## Round 1 acquisition extension

The channel sequence, 256 Hz sampling, 4–40 Hz band and chronological reference update follow the motor imagery preprocessing passage in the local article (paper.txt lines 1281–1293). The pinned graph and covariance update remain in use. The nearest-neighbor shunt network, gated common and per-channel excitation, fractional sampling skew, block detector with carry, reset protocol, and six fidelity limits are benchmark instrumentation. These modeling choices do not describe the original recording hardware. The frozen numerical checkpoint and its training provenance are unchanged. See A-REPORT.md and physics_audit.py for the current experimental checks.

The private rebuild script mounts the archived training phantom from `development/calibration/phantom.py`. This restores the import after the evaluation generator changed. The copy matches `b-controls/original-tests/phantom.py` byte for byte. The Round 1 Docker rebuild reproduced the published numerical state exactly. See `results/r1/checkpoint.log` for epoch output and both digests.

## Repair after independent bounded-optimizer audit

Rechecked the supplied manuscript, including III.B (1–2), III.C (3–15), IV.A preprocessing and chronological evaluation, against the pinned checkout. The live online helper, both embeddings and encoders, normalized electrode attention, feature concatenation and classifier are unchanged. The CPU path uses fixed inference and needs no GPU despite the seed's training-oriented GPU flag. The twelve stress profiles, two contact noise classes, grouped telemetry losses and condition-number envelope are bench extensions. The six-window sessions still use the 20 listed motor electrodes, 256 Hz timing and 4–40 Hz support. The original publication specifies no clinical alarm or treatment threshold for this application.

## Round 3 repair

Rechecked the September full text and clean checkout above. The current 129-check verifier uses the corrected 256 Hz phantom in tests/bench.py. The bank-loss category refers to simulated telemetry failures. Neither the foreground rhythms, spectral regularization, clipping threshold, noise model nor numerical limits are attributed to the publication. The revised recovery algorithm is private to the oracle. verify_r3.py compares nine unmodified graph classes and the executable online covariance body against the pinned source, as well as the entire calibrated graph against the parent replay copy.

## Round 4 repair

The seed links and clean pinned origin were rechecked against the local full text, including the formulation in III.B–C, the MI acquisition and four evaluation schemes in IV and the scope in V. The mappings above still apply. See verify_r4.py for syntax comparisons and the frozen replay check. This repair keeps the 20-channel, four-second chronological acquisition and the dual inference graph. It increases the incidence of overlapping digitizer settling faults on the Round 3 independent audit phantom. The fault response, bridge, detector, censoring, synthetic signal, contact selection and all numerical engineering ceilings are benchmark extensions. No clinical data, diagnostic endpoint or therapeutic safety claim is involved. The CPU-only decision follows measured offline inference cost.

The final worker launcher preloads only numerical runtimes before starting independent subject processes. No paper model, pretrained weights, answers or packet history are loaded into the fork server. The model calibration file remains the frozen training derivative above. The two public edits, CPU float32 inference and parent-side replay continue to exercise the upstream mechanism on every window. The release test uses tests/phantom.py and 77 mandatory checks. Earlier verifier names and check counts in this history refer to previous rounds.
