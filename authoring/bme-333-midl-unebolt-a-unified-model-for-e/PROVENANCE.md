# Private provenance and strong-fit decision

Yamin Li, Ange Lou, Chang Li, Shiyu Wang, Haatef Pourmotabbed, Ziyuan Xu, Shengchao Zhang, Dario J. Englot, Soheil Kolouri, Daniel Moyer, Roza G. Bayrak, and Catie Chang. “UnEBOLT: A Unified Model for EEG-to-BOLD Translation and Functional Connectivity Reconstruction.” MIDL 2026, Proceedings of Machine Learning Research 315, 2338–2351 (2026). Full paper, CC BY 4.0. The seed reports no DOI.

[Paper](https://raw.githubusercontent.com/mlresearch/v315/main/assets/li26g/li26g.pdf) · [official source](https://github.com/neurdylab/unebolt) · verified HEAD `09a382897b85820854ddd4e47a1f851fa43d32d9`. Local paper.pdf, paper.txt and upstream-repo are symlinks to the prefetched objects. Upstream GPL v3 license is included verbatim as COPYING. Source excerpts carry change notices.

## Equation and execution map

The equations in §2 are unnumbered. The following identifies them by page and expression.

|Paper|Upstream implementation|Use here|
|---|---|---|
|§2.1 p.2340, Yhat_t = f(X[t-T:t]), §3.1 p.2343|dataset_maker/preproc.py epoching_seq2one, dataset_maker/hf_data.py _segment_scan, inference.py predict_scan|26 channels, 200 Hz, 16 preceding seconds. Pipeline and test runner assemble 16 ordered patches and use a one-second TR.|
|§2.2 Fig.1 pp.2340–41, channel patches and spectra at w_l = w_b 2^l|models/model_multiscale.py MSSEncoder.stft lines 141–151, forward 153ff, models/unebolt_model.py forward_ts_features|Retain non-centered non-overlap magnitude transform in spectral.py with explicit rectangular window. Reference uses the one-second scale and complementary time/phase measurements. Solver replaces patch representation.|
|§2.2 pp.2341–42 g = sigmoid(W2 GELU(W1 concat)), fused = g tmp + (1-g) mss|models/unebolt_model.py GatedFusion lines 13–32 and forward 443|Exact module in model.py, called by frozen grader on every test frame and by reference during fitting.|
|§2.2 p.2342 concat with ROI table, residual e + scale up(ReLU(down(e))), per-region heads|models/unebolt_model.py Adapter_Layer lines 248–306, model construction 350–359, forward 445–454|Retain adapter, lookup, conditioning loop, and heads. Fix dormant layer-norm dimension name. Synthetic fixed parameters, 8 fused coordinates, 32 ROIs, 24 bottleneck units.|
|§2.2 p.2342 multi-objective loss, §3.1|customized_losses.py CustomMSECorrLoss.forward and dataset_maker/get_datasets.py SequentialBatchSampler|Separate amplitude, temporal and spatial scores on ordered scans. Use RMSE and two Pearson deficits as independent ceilings instead of weighted training loss.|
|§3.2, Table 1, Fig.4, Appendix A Table 3|inference.py scan_metrics, utils.py fc_matrix, fc_edges, conn_mse, f1_edges lines 543ff|Upper triangle, FC RMSE and a local 60 s extension. Original strongest-quarter F1 diagnostic. Score by subject then regime.|
|§3.2.3 Table 2 and §4|README data options, main.py lines 242–255 permit scratch initialization|Study condition change with paired calibration and unseen transfer run for each new synthetic subject. No training split, clinical data, scanner files, pretrained checkpoint or external services required.|

## Scope

Strong fit for the decoder and EEG frontend engineering problem. The complete paper includes 29 resting scans in 22 healthy subjects, 64/128/256 regions, intra-scan and held-out evaluation, plus 16 task scans in 10 subjects with 23 common channels. It introduces no treatment rule or clinical safety threshold. This benchmark is a reduced deterministic systems experiment. Its scalp mixing, interference, narrowband phase and envelope drives, vascular responses and atlas weights are synthetic extensions. It does not reproduce the pretrained transformer, clinical accuracy, or cross-subject training results. The released optional pretraining path and external data loader are excluded. The retained core is evaluated directly against physical waveforms, and no learned checkpoint or GPU is needed.
