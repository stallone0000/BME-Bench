# Private grounding

Ujunwa Mgboh, Rafi Ibn Sultan, Joshua Kim, Kundan Thind, Dongxiao Zhu. *FluenceFormer: Transformer-Driven Multi-Beam Fluence Map Regression for Radiotherapy Planning*. MIDL 2026 (acceptance identified by the official README), PMLR manuscript pp. 1–16, arXiv 2512.22425v2, 5 March 2026. https://arxiv.org/pdf/2512.22425v2.pdf . No DOI in the seed.
https://github.com/ujunwamgboh/fluenceformer at 804ec7799cca82d5341d2c8045943b27b62ce4a1 (verified against HEAD). Original named license retained in UPSTREAM-LICENSE for distribution alongside the benchmark outside the blinded workspace. See paper.txt and upstream-repo symlinks. Source paths below are relative to src/prostate_fluence.

| Paper | Code evidence and benchmark interpretation |
|---|---|
| §§2.1–2.2.1, (1)–(3), Fig 1 | dataset.py Stage2BeamDataset and run_train_and_infer.py load_patient_arrays read existing dose. No corresponding stage-one trainer at this SHA. We supply an imperfect sampled 3-D dose prior in place of stage one, exploring the conditioning sensitivity of Table 4. |
| §2.2.2, (4)–(6), §§2.4–5 | utils.py deg2vec, config.py BEAM_ANGLES, dataset.py __getitem__, predict_save.py predict_patient_9_fluences. Code uses CT, contour, dose and two angular channels rather than only the paper's last three, mid-slice at inference. We project the anatomy and dose into beam coordinates and keep five channels, angle encoding, nine beams, ReLU. Replace align_pred_to_gt's unavailable truth with an inverse alignment problem. |
| Fig 1, Tables 2–3, 5 | models/builders.py build_nnformer and models/custom_nets.py NNFormer2D, PoolMHSA2D. Released minimal encoder/decoder does not invoke the attention class. Our reduced model connects it at the bottleneck. |
| §2.3 (7)–(11), Table 6 | losses.py pafr_loss, corr_loss, train_eval.py train_epoch and run_train_and_infer.py train_far. Code compares absolute derivative magnitudes and uses fixed 128² normalization. Adapt normalization to field dimensions, retain the beamwise reductions for fitting. Evaluate signed derivative error and relative integrated energy per beam following the paper. |
| §§3.1–3.5, Tables 1,4, Fig 4 | train_eval.py evaluate_metrics computes batch energy, MAE, PSNR and SSIM. No Eclipse, DVH or gamma implementation released. Extend with synthetic influence matrices and recalculated target / organ dose checks. No replication claim for patient results, TPS, or MLC deliverability. |

## Adaptation record

The shipped environment maps models/custom_nets.py to network.py (FieldNet, width 8), losses.py to losses.py, utils.py and the inference part of predict_save.py to predict.py, and the assignment part of predict_save.py to the editable predict_save.py. All adapted sources carry modification notices. The license in the agent image contains the anonymous Apache 2.0 terms. Keep UPSTREAM-LICENSE with the artifact when transferring it outside the blinded evaluation. The small checkpoint was produced locally with fit.py, using a separate training profile variant and the fixed CPU build. The upstream checkout contains neither the patient data nor that checkpoint.
