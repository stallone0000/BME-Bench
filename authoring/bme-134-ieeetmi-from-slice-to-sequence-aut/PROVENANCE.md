# Private source record

Qinji Yu, Yirui Wang, Ke Yan, Dandan Zheng, Dashan Ai, Dazhou Guo, Zhanghexuan Ji, Yanzhou Su, Yun Bian, Xiaowei Ding, Yi Guo, Kuaile Zhao, Le Lu, Na Shen, Xianghua Ye and Dakai Jin. “From Slice to Sequence: Autoregressive Tracking Transformer for Consistent 3-D Lymph Node Detection in CT Scans.” IEEE Transactions on Medical Imaging (IEEE TMI), 2026. DOI 10.1109/tmi.2026.3701886. Publication metadata per seed, author list per official README. The prefetched full text is the earlier version “From Slices to Sequences: Autoregressive Tracking Transformer for Cohesive and Consistent 3D Lymph Node Detection in CT Scans”, arXiv:2503.07933v2 (13 March 2025), https://arxiv.org/pdf/2503.07933.pdf. Numbering below is from that text, including the supplement.

Repository https://github.com/alibaba-damo-academy/ln-tracker at 378d79e746372165ef12cd32c6a32a5feb6650dc (git rev-parse HEAD checked). All three local resources are symlinks to the seed cache. No upstream changes.

| Paper | Source relative to upstream-repo | Scope |
|---|---|---|
| §§1, 3.1, Fig 3, supplement §§6.1, 6.4 | src/models/resnet_mulan.py, src/datasets/load_ct_img.py, src/models/ln_tracker/ln_tracker_encoder.py | Low contrast, coarse z, closely spaced instances and tubular mimics. Substitute noisy CT sections and jittered encoder proposals for training and frozen CNN weights. Use the LN clipping window, deliberately vary native spacing. |
| §3.2 Eqs 1–2, supplement §6.3 | src/models/ln_tracker/ln_tracker.py:182–311, src/modeling/matcher.py, src/modeling/criterion.py | Reference matching, split targets, focal and box losses are training context only. |
| §3.2 Eq 3, Fig 4, supplement §6.2 | src/models/ln_tracker/ln_tracker_decoder.py:330–347,390–444,475–538,557–590 and src/models/dino/dino_decoder.py:210–212,245–250 | Inference extraction in decoder.py retains top proposal gathering, prepended queries/anchors, asymmetric mask, self attention residual and iterative box prediction. Single layer with fixed analytic weights, CPU and one feature scale. |
| §3.2 Eq 4, supplement Fig 1 | src/models/ln_tracker/ln_tracker.py:290–323, src/models/ln_tracker/ln_tracker_decoder.py:527–536 | Adjacent projected query dot product. Use sigmoid at inference with fixed descriptors. No BCE training or claim to reproduce fitted parameters. |
| §3.3 Algorithm 1, §4.2 | eval_track.py:127–135, src/evaluation/evaluation_hook.py:706–1044, src/utils/box_ops.py:37–57, src/utils/utils.py:27–31 | Single-direction inference in evaluation_hook.py with feedback of queries and reference points, identity retention, births and termination. Adapted to continuous boxes, configurable decision heads and end-of-volume flush. Upstream hook has IoU matching variants. Explicit similarity is used here following the paper. |
| §§4.1–4.3 Tables 1,2,4, Fig 5, supplement §7 | src/evaluation/lesion_25D_eval.py:170–239, src/evaluation/detection_eval.py:30–93 | Original 3D IoU >0.1, sensitivity at 1/2/4/8 FP and AP across four LN cohorts plus lung/prostate transfer. Here retain the detection floor with identity-aware geometry, size and trajectory costs to expose splits/merges. No treatment or clinical-use thresholds are inferred. |

## Second repair

The decoder, feedback, projection and identity paths above remain intact. The additive line artifacts, correlated background and motion in tests/volumes.py are controlled phantom stressors. The robust line-offset removal, subpixel section fitting, online pole decision and shared translation fit in solution are benchmark engineering extensions. Neither those stressors nor the accuracy thresholds are claims about the paper's patient cohorts. The base supports GPU computation but the extracted single-scale inference path runs on CPU.

## Third repair

The current tests/phantom.py extends the independent review generator archived in round3/original. It crosses each challenge with paired acquisition strata and introduces a second tubular mimic and common motion steps. The additional center displacement loss measures tracking in units of the local point spread width. This metric and the synthetic ranges are benchmark choices. The new profile search, confidence weighting and censoring of samples dominated by another fitted focus extend the measurement heads without changing the protected operators mapped above.
