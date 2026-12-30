# Private source record

Sicheng Dai, Hongwang Xiao, Shan Yu and Qiwei Ye. *Autoregressive Visual Decoding from EEG Signals*. ICLR 2026. [Full text, arXiv:2602.22555v2, 9 March 2026](https://arxiv.org/pdf/2602.22555v2.pdf). Seed DOI field empty. The local paper.pdf, paper.txt and upstream-repo links point at the prefetched originals. [Official repository](https://github.com/ddicee/avde), git HEAD verified as `3be06a90ae69932c203bf4ae45d90803d8e752ed`. No license file or source license header in the selected files.

## Grounding

|Paper|Upstream implementation and scope|
|---|---|
|§2.1 (1)–(3), Fig. 2|models/labram.py TemporalConv.forward, NeuralTransformer.forward_features, Block and Attention. Temporal patches, convolution, spatial and temporal position embeddings, attention over the epoch. eeg_data/preprocess_utils.py epoching and mvnn handle acquisition and session covariance.|
|§2.2 (4)–(5)|loss.py ClipLoss.forward, models/labram.py NeuralTransformer.forward, engine_for_finetuning.py train_one_epoch and evaluate, run_labram_finetuning.py. Paired contrastive and squared error alignment. The engine uses alpha=.8 on regression and a factor of ten, whereas the paper assigns .8 to contrastive loss.|
|§2.3 (6), §3.6 Fig. 4|models/vqvae.py img_to_idxBl and embed_to_img, models/quant.py VectorQuantizer2.f_to_idxBl_or_fhat and embed_to_fhat. Quantization of residuals and intermediate cumulative reconstructions.|
|§2.3 (7), Fig. 2, Appendix B Table 6|models/var_eeg.py VAREEG.__init__, forward, autoregressive_infer_cfg. Projected neural start, per-level position and block-causal mask. models/basic_var.py AdaLNSelfAttn, SelfAttention and AdaLNBeforeHead. trainer_eeg.py train_step uses teacher-forced token cross entropy.|
|§2.3 (8)|models/quant.py idxBl_to_var_input and get_next_autoregressive_input. Source uses bicubic expansion and area reduction with residual transforms despite the text's bilinear description. Benchmark follows source.|
|§§3.1–3.5, Appendix C–E|eeg_data/dataset.py, eeg_data/preprocess_utils.py, engine_for_finetuning.py evaluate, train_eeg.py and trainer_eeg.py eval_ep. RSVP, 63 electrodes, 200 ms pre-onset baseline, 200 Hz after resampling, 0–1 s post-onset, repeated test presentations. Within/cross-subject top-1/5 of 200, pixel correlation, SSIM and feature identification, intermediate scales and subject variability. Secondary 80-class EEG and MEG evaluations. Token validation is present, full image evaluation scripts are absent. No clinical decision, dosing or safety threshold specified.|

## Fit and adaptation

The full training recipe requires external EEG/image features and checkpoints (train_eeg.py 104–113, eeg_data/dataset.py 31–55). Table 3 reports 425.3M parameters and 1809.63 MB for single-image GPU inference. The scale factorization, learned conditional attention and residual code operations are parameterized and run independently of those checkpoints. The task targets §2.3 inference with an uncertain neural condition. It replaces the large feature encoders by a calibrated evoked-field inverse and a contrast screen. It does not attempt natural-image reproduction or make clinical claims.

vendor.py extracts the quantizer, transformer, attention and drop-path modules. The compact model takes eight neural coordinates and has two 48-wide blocks, a scalar 17-entry codebook and four scales. train.py trains the frozen calibration once on contrast patterns via the actual greedy tokenizer, teacher context and masked cross entropy. Only numeric parameters ship. The inference extension uses soft token barycenters for deterministic output. Lost event association, nuisance fields, stochastic phantom calibration, risk metrics and bounds are benchmark additions. No test-time fitting, external patient records or downloaded weights.

## Source detail and reproducibility

The exact extraction ranges at this commit (one-based, inclusive) are models/var_eeg.py 1–6, 10, 14–48, 51–52, 54–58, 61, 65–99, 107–126 and 195–240, models/basic_var.py 1–7, 15 and 25–EOF, models/quant.py 1–6, 14–42, 107–166 and 169–EOF, and models/helpers.py 1–3 and 39–60. The cleaned copy omits distributed training and optional fused kernels. The input projection takes eight coordinates. The student extension point occupies the inference role of models/var_eeg.py lines 128–193. No upstream .git data or paper file goes in the build context.

The frozen instrument was generated before evaluation with seed 73 and 3,200 CPU updates on 48 freshly sampled contrast screens per update. Its artifact is a flat little-endian float32 array in PyTorch parameter traversal order. Training used the specified ARM64 base, OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, PYTHONPATH=/workspace, Python 3, and the cleaned environment as the working directory with train.py mounted separately. Regenerate only in a scratch workspace. The final parameter digest appears in PUBLIC-HANDOFF.md. The author-time training log is train.log. The verifier and solution do not train.

## Round 1 additions

The source implementation and weights are unchanged. The extension now represents a contrast reversal protocol with an attended target and a recurring foil. The linear adaptation model, attention evoked potential, joint slot scheduling, early release and error ceilings are simulated benchmark choices. They are not reported performance figures from the paper or clinical thresholds. They preserve the original repeated presentation, neural conditioning, masked transformer and multiscale residual readout.

The archived Round 0 author materials are under round0/. The independent Round 0 reports at the authoring root describe the earlier task. The Round 1 controls live in a-controls/. The original winning patches and their provenance check are under a-controls/r0_winner/. Run python3 a-controls/r0_winner/check.py from this directory to compare against the recorded session and easy-pool archive. The current Docker runner and acceptance checks are documented in A-REPORT.md.

## Round 2 additions

The frozen inference code, calibration and paper mapping above still apply. Re-extracting the four modules from the prefetched checkout and comparing them with the starter is automated by check_upstream.py. The new counterphase controller, optical reference, shared electrical pickup, invariance checks, error limits and causal acquisition generator are simulated engineering extensions. They do not describe the paper's hardware or claim clinical validation. The optical reference is a noisy signed reading per run. It is never an image or a slot annotation.

Round 1 author materials are archived under round1/. The Round 1 B and C reports at the authoring root predate this revision. Round 2 uses the six acquisition profiles of the independent Round 1 verifier as a starting point. The display controller, shared interference, signal amplitudes, trial draws, deadlines' acquisition procedure, protocol checks, full-render verification and grade limits are documented in the Round 2 report. The replay under a-controls/r1_winner/ rebuilds the actual winning files from the session recorded by HARBOR-SOL62M-R1.json and the Round 1 archive. All private authoring scripts, solver files, reports and Docker logs stay outside the task.
