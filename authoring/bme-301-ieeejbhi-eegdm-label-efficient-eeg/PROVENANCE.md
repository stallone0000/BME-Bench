# Grounding

Jia Hong Puah, Sim Kuan Goh, Ziwei Zhang, Zixuan Ye, Chow Khuen Chan, Kheng Seang Lim, Si Lei Fong, Kok Sin Woon, and Cuntai Guan. “EEGDM: Label-Efficient EEG Representation Learning with Generative Diffusion Model.” IEEE Journal of Biomedical and Health Informatics (IEEE JBHI), accepted 2026. DOI 10.1109/JBHI.2026.3737616. Local full text and PDF symlinked to the prefetched v5, https://arxiv.org/pdf/2508.14086v5.pdf.

Official https://github.com/jhpuah/eegdm at 003b5a2a016b2f02788ea5693d8b7cd00b6bd969 (verified from git HEAD). Source tree read only. No repository-level license file found. No redistribution license inferred.

|Paper|Repository|Adaptation|
|---|---|---|
|III-A.1 (1)–(4), III-B.3b, IV-B|model/diffusion_model_pl.py forward_sample, get_pred_target, training_step, conf/pretrain/base.yaml, src/pretrain.py|Author-time cosine forward corruption and velocity MSE in pretrain.py. No reverse sampling (2) needed at inference.|
|III-A.2 (5a,b)–(8), III-B.1, Fig 2|model/s4standalone.py SSMKernelDiag, log_vandermonde_naive and FFTConv, model/diffusion_model.py WavenetBlock and Wavenet, model/util.py calc_diffusion_step_embedding|Retained diagonal ZOH, bidirectional FFT with upstream reverse offset, residual stack, step and channel conditioning, gate queries. CPU-only specialization omits native extensions, unused options and training dependencies.|
|III-B.3a (9), IV-A|src/util.py div_100_staged_mu_law and staged_mu_law, src/preprocessing.py|200 Hz, five seconds, microvolt scaling and piecewise companding.|
|III-B.2 and III-B.3c, Figs 3–4, V-B.2–3 and Tables III–VI|model/classifier.py LatentActivityExtractor, LatentActivityReducer, LatentActivityDecoder, TransformerClassifier, src/caching.py|Keep extractor and reducer. Shorter mean and SD pools for transient localization. Replace trained attention and global class readout with subject-specific channel/layer fusion and temporal waveform decoding.|
|IV-A,C and V-C.1–2, Tables I, VII, X, XI|src/finetune.py, model/classifier_pl.py, src/report.py, conf/finetune|Motivation only. TUEV spike/slow waves versus ocular, artifact and background, transfer to CHB-MIT seizure detection and IIIC classification, scarce labels and subject shift. No paper metric replication or patient-level claims.|

The published 20-layer 128-wide backbone and full training runs are outside this budget. This is a reduced diffusion pretraining and frozen-feature downstream extension using synthetic scalp signals. The paper specifies no therapy or alarm safety limits. All output bounds and error budgets here are engineering tests on phantoms.

## Local reproduction

The private vendor.py reads the pinned checkout without generating bytecode in it. It keeps the forward model, the native PyTorch log-Vandermonde implementation, the active diagonal kernel branch and the frozen feature classes. It drops docstrings, comments, experimental dependencies and unused code paths. The fixed release was checked against the original checkout using compare.sh. The 6,849 parameters in environment/weights.json were learned here, with no imported clinical checkpoints. The 50-step schedule is indexed 0 through 49 in code. The self-supervised optimization targets velocity, with no noise added at downstream extraction.

For provenance verification, rebuild using gate.sh. Run compare.sh with the image present. To regenerate the author-time checkpoint separately, place pretrain.py alongside the shipped encoder and model package in an empty scratch working directory in that image and execute python3 pretrain.py. Its output is weights.json. Model training is outside verification.

| Evidence | SHA-256 |
|---|---|
| paper.pdf | d734aeb75d736a0e3cb503de697cf1396457efbfa62d0af247e2ce52fdc21c45 |
| paper.txt | 9c0924c53851b619ba072526d2db9d2049b4c7444ead4da33a2f8c2d1062a456 |

## Repair scope

The 2026 article and pinned checkout establish the representation path and the event-versus-artifact context. The same-side burst train, the higher proportion of faint epochs, per-source voltage targets and both weak-epoch metrics are synthetic downstream benchmark design choices. None is a clinical threshold from the publication. The revised decoder uses the original per-lead gate deviations as local contact evidence and refits superposed responses on the same pooling grid. No encoder source, weights or paper links changed in the repair. The exact upstream comparison for this build is in `runs/repair/equivalence.log`.
