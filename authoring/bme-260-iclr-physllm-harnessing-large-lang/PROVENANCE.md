# Private provenance and fit

Yiping Xie, Bo Zhao, Mingtong Dai, Jian-Ping Zhou, Yue Sun, Tao Tan, Weicheng Xie, Linlin Shen and Zitong Yu. “PhysLLM: Harnessing Large Language Models for Cross-Modal Remote Physiological Sensing.” International Conference on Learning Representations (ICLR), 2026. arXiv:2505.03621v2, 5 March 2026. https://arxiv.org/pdf/2505.03621v2.pdf (no DOI in seed).

Official source https://github.com/alex036225/physllm at 834fb058be01845260a81b71c5a99dd888aa87d8 (verified git HEAD). The three symlinks point to the supplied read-only snapshot. Paths below relative to upstream-repo, with M = neural_methods/model/MLLMTrack.

| Paper | Implementation and differences |
|---|---|
| §3.1 Fig. 2, App. B | neural_methods/model/Phys/PhysNet.py and neural_methods/model/PhysLLMModules/processors/video_encoder.py supply waveform and multiscale activations. M/New.py forward passes the waveform through tsmoudle. |
| §3.1 (1–5), App. C Algorithm 1 and (21–34), §4.4 Table 4 | M/New.py:445–519 TimeSeriesMoudle, also M/PhysLLM_real.py:349 onward. _norm, _ewma_filter, forward DWT/IDWT and dwt_ratio implement the independently defined time series algorithm. The loop over len(y) actually mixes batch members, epsilon is unused and torch.std defaults to sample variance. Use the paper's time axis, population scale, epsilon 1e-5 and alpha 0.8. The appendix's uncorrelated-input argument gives no stationarity guarantee for real pulse signals. |
| §3.1 (6–8) Fig. 3 | M/feature_fusion.py MMFusion and M/MMFuser.py MMFuser project and mix via cross/self attention (gamma labels swapped). |
| §3.1 (9–13) | M/New.py process_rppg_sequence, mapping_layer, shared CATBlock1 acting on both projections. M/PhysLLM_real.py instead has learnable queries. |
| §3.2 (14–19), Fig. 4, App. E | M/New.py:312–414 computes statistics, trends and FFT autocorrelation lags but only embeds some statistics. M/prompt_token.py AttentiveCompressor is a query attention variant. The public environment encoder in neural_methods/model/PhysLLMModules/processors/env_encoder.py and prompt concatenation do not reproduce the full captioner and weighted three-way fusion. |
| §3.3 (20) | neural_methods/trainer/PhysLLMTrainer.py:68,118 waveform MSE. main.py also dispatches a distinct Phys/PhysLLM.py path. |
| §§4.1–4.5, Apps. A, D, F–H | dataset/data_loader/{UBFCrPPG,PURE,BUAA,MMPD}Loader.py, evaluation/metrics.py, evaluation/post_process.py. Within and across domains (two or three sources), HR MAE/RMSE/between-subject correlation, motion, light, skin tone, occlusion, BVP and spectra. RR is supplementary. No treatment rules or clinical safety cutoffs. |

## Stage 0 decision

Pass for the separately specified, ablated waveform algorithm. Its complete inference operator takes a batch of real-valued pulse sequences, with no learned dependency except a scalar blend. Use deterministic fixed blend on CPU, three coif6 levels via PyWavelets in place of pytorch_wavelets. Extend this module on the input side and the upstream evaluation processor on the output side. Replace encoder observations at that interface with 30 Hz synthetic regional pulse estimates subject to optical interference. The grading boundary always executes Algorithm 1. This is a subsystem benchmark. Reproducing the full learned architecture would require absent video/face and inference checkpoints (README, configs/physllm_only_test_zpu_example.yaml, processors/abstract_base.py), LLM weights and training (App. B, DeepSeek-1.5B, A100). No such claim or download is made. Retain upstream LICENSE including §3.2 restrictions. Synthetic signals only.
