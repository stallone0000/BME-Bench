# Private provenance

Shenghao Zhu, Yifei Chen, Shuo Jiang, Weihong Chen, Chang Liu, Yuanhan Wang, Xu Chen, Yifan Ke, Feiwei Qin, Changmiao Wang and Zhu Zhu. “XLSTM-HVED: Cross-Modal Brain Tumor Segmentation and MRI Reconstruction Method Using Vision XLSTM and Heteromodal Variational Encoder-Decoder.” 2025 IEEE 22nd International Symposium on Biomedical Imaging (ISBI), pp. 1–5. Venue and year per seed and repository citation. Full text consulted in paper.txt (five-page PDF https://arxiv.org/pdf/2412.07804v4.pdf, revision dated 23 Dec 2026). Seed DOI blank.

Official source https://github.com/quanato607/xlstm-hved at c1e1542b31842ef6a8934837d9b7c12dc580bae1 (verified local Git HEAD). No top-level license or attribution headers in extracted blocks. Keep this mapping with the private materials.

| Paper | Implementation and benchmark scope |
|---|---|
| §1 and §2.1, Fig. 1 | RA_HVED.py XLSTM_HVED (944–957), AbstractFusion3DUNet.forward (especially 570–649). Joint segmentation and completion with absent contrasts. |
| §2.2 | buildingblocks.py ProductOfExperts (846–867), ProductOfExperts2 for batched drops, RA_HVED.py mod_mu/logvar, reparametrize(valid=True). Independent diagonal Gaussians plus prior, reciprocal summed precision for variance and precision-weighted mean. Extract first operator and use posterior mean at inference. |
| §2.3 and Fig. 2 left | UxLSTM/nnunetv2/nets/vil_layer.py forward_patch_token and vision_lstm.py parallel_stabilized_simple (48–132), MatrixLSTMCell. Log cumulative forget gates, causal query-key covariance retrieval with stabilized normalizer. Extract cell kernel, use bounded spatial sequences and fixed projections. |
| §2.4 and Fig. 2 right | RA_HVED.py Seg_Recon_DuSFEDecoder.forward (around 158–199), modules/DuSFE.py DuSEAttention (89–157). Pooled vector fusion and local spatial fusion gate both branches before final projection. Use actual forward (residual sum and batch normalization), with deterministic weights. |
| §3.1–3.3, Tables 1–2 | BraTSdataset.py load_subject_data 325ff, evaluation.py 350ff, metrics.py DiceRegion and getHausdorff_KD, README. Registered 1 mm input order T1c,T1,FLAIR,T2 differs from printed table order. WT={1,2,3}, TC={1,3}, ET={3}, exclude cavity 4. All 15 nonempty subsets. Paper compares Dice and HD95 and ablates each mechanism. We retain nested Dice and add direct completion errors. |
| §5 | Retrospective open data study. No intervention constraints or explicit numerical safety limits. Here only synthetic data, with anatomical and numerical consistency checks. |

The text has no numbered equations or numbered algorithms. Reported training (V100, batch 2, 72 hours, 80/20 split) is outside scope. The benchmark adapts core inference operators to a reduced physical latent space, replacing learned weights and full-volume CNNs. It does not reproduce reported clinical performance.

## Sanitized extraction crosswalk

* buildingblocks.py ProductOfExperts.forward → environment/fusion.py GaussianBank.forward. The task adds the calibrate extension within the class. Posterior compatibility and uncertainty are transformed in engine.infer.
* UxLSTM/nnunetv2/nets/vision_lstm.py parallel_stabilized_simple → environment/memory.py retrieve. Full spatial flattening is replaced by separate bidirectional pooled lines in engine.spatial. The gate preactivations and query, key and value projections are fixed for this small-volume setting.
* modules/DuSFE.py DuSEAttention → environment/branches.py PairedGate. The two unused conv_fuse parameters are omitted. The task adds the decode extension within the class. We set fixed weights in engine.gate and apply a paired readout at native resolution.
* The phantom, signal model, metric implementation, inference hooks, private control code and solver are benchmark adaptations. These were not supplied by the paper authors.

## Repair verification

The local five-page text and pinned source were rechecked before repair. The script `python3 verify-source.py` checks the checkout commit against the seed, then compares executable statement ASTs after omitting leading function docstrings. ProductOfExperts.forward, parallel_stabilized_simple and DuSEAttention.forward match their three anonymous counterparts exactly. The recorded output is in repair/source.log. The calibration, spatial grouping, inverse, task-specific score, fixed projections and reduced inference graph remain adaptations.
