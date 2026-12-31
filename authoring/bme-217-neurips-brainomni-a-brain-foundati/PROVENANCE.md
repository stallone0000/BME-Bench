# Private grounding

Qinfan Xiao, Ziyun Cui, Chi Zhang, Siqi Chen, Wen Wu, Andrew Thwaites, Alexandra Woolgar, Bowen Zhou and Chao Zhang. *BrainOmni: A Brain Foundation Model for Unified EEG and MEG Signals*. 39th Conference on Neural Information Processing Systems (NeurIPS 2025), 2025. https://arxiv.org/pdf/2505.18185v3.pdf (15 October 2025). No DOI supplied.

Official source https://github.com/opentslab/brainomni at 340d6b5aba886af76b217272cdb3251651e9bf16 (local Git HEAD checked). The three local links point directly at the shared prefetch. Both MIT notices retained.

| Paper | Repository and use |
|---|---|
| §2.1, §3.1, Appendix E Algorithm 1 | factory/utils.py extract_pos_sensor_type, normalize_pos, sensortype_wise_normalize, _auto_detect_bad_channels. Coordinates and EEG/GRAD/MAG conventions, 256 Hz and type references motivate the phantom. The code uses Euclidean log-spectrum distance and group scaling. The task supplies calibration and models faults directly instead of assuming successful interpolation. |
| §2.2 Fig. 1, Appendix B.1 (7–14), B.2 (15–17), G | model_utils/module.py BrainSensorModule, BrainTokenizerEncoder, BackWardSolution and ForwardSolution. Appendix B describes the linear lead field and regularized inverse as analogues, not a numerical head solver in the repository. Use the actual forward attention block with two signed heads calibrated to idealized current dipole fields, with sensor queries and source keys/values as in code. Extend the inverse block to estimate time-varying latent currents from damaged recordings. |
| §2.2 quantization, (4), Appendix K Table 10 | model_utils/module.py BrainQuantizer, model_utils/vq.py EuclideanCodebook and RVQ.encode, braintokenizer/model.py forward. Keep Euclidean lookup, embedding and residual loop, replace trained entries with fixed embedded bit planes, add selective transmission. 16 sources, 512 samples, 4 stages. No training, EMA or commitment gradients required. |
| §2.2 (1–5), §4.2 Table 4, ablations Tables 6–7 and Fig. 4 | model_utils/loss.py get_time_loss, get_frequency_domain_loss, get_pcc, braintokenizer/metrics.py and braintokenizer/model.py forward. Use real time and periodic Hamming amplitude losses, add temporal difference, hidden-channel and latent fidelity. Reference implements an engineering extension of masked cross-device reconstruction, not reproduction of reported scores. |
| §2.3 (6), Fig. 2, Appendix D | brainomni/model.py forward and compute_cross_entropy, model_utils/attn.py SpatialTemporalAttentionBlock. Masked second-stage learning and downstream five-fold cross-subject BACC are outside this first-stage benchmark. |

The paper describes no therapeutic limits. It notes generalization limitations in Appendix A. The task uses synthetic channels and engineering constraints only. No clinical performance inference. CPU inference avoids distributed pretraining, private recordings, and checkpoint downloads.

### Source retention audit

* spatial.py starts with model_utils/module.py imports and both full cross-attention blocks (original lines 34–86). The extra method belongs to the latter class. The precomputed sensor signature specializes the physical metadata path. It takes the place of the learned MLP. This is a deterministic extension of the first stage.
* codec.py retains the model_utils/vq.py EuclideanCodebook search, lookup, encode and decode and the RVQ.encode residual loop. Training-only code, distributed imports and projections are omitted. The receiver accepts an additional omission sentinel.
* losses.py contains the active model_utils/loss.py waveform, correlation and spectral functions. The verifier uses waveform L1 twice and the amplitude component of the frequency loss. The paper's PCC and phase terms are not separate grading axes.
* §4.2 holds out the SynAmps2 and NeuroImaging systems for reconstruction. This task varies synthetic device layouts rather than distributing data from those studies. The numerical field, contact process, current prior, finite bitrate and all acceptance thresholds are benchmark choices.

### Repair verification

The prefetch links were checked against all three seed paths and the repository HEAD was verified again. The method bodies in solution/ extend the inverse and the rate-limited stage of the tokenizer. Block variance inference, prior whitening, per-frequency preconditioning, rate allocation, lattice search and temporal scoring are benchmark engineering choices. They are not claims about the training procedure in the paper. The independent grader implements the waveform and magnitude formulas directly. The private repair/checks.py compares them with the retained loss functions on reconstructed fields. The worker and receiver use real calibrated forward attention and residual codebook operations.

### Round 1 engineering extension

The pinned repository still resolves to 340d6b5aba886af76b217272cdb3251651e9bf16. The archived public spatial, codec, device, run, loss and license files remain byte-identical in the starter. Round 1 uses the retained time and Hamming magnitude losses directly in the independent receiver. The fifth score now covers normalized within-modality differences on four requested hidden pairs during playback. This supersedes the first-difference score described above. The synchronized front-end range changes, two separate mismatches, connected-bank centering convention and differential playback request are synthetic engineering stressors. The source paper supplies the spatial, quantization and reconstruction context. It makes no claim about these new stressors or the resulting thresholds. No real subject observations, trained checkpoints or external downloads are involved.

### Round 2 engineering extension

The same upstream commit and the two original notices are retained. The local helmet displacement Jacobians, motion process, switched additive monitor paths and simultaneous full and prefix-only telemetry are synthetic engineering extensions. The generator differentiates the softened magnetic field of each dipole with respect to translations, references the derivatives by modality and holds the scalp electrodes fixed in head coordinates. The trusted grader uses the original waveform and periodic Hamming magnitude functions and decodes the same words at both depths. Recovery is scored on a stack of current and missing-field residuals. No subject data, model downloads or claims of clinical validity are involved.
