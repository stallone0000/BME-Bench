# Private grounding

Shaocong Wang, Tong Liu, Yihan Li, Ming Li, Kairui Wen, Pei Yang, Wenqi Ji, Minjing Yu and Yong-Jin Liu. “EEGDM: Learning EEG Representation with Latent Diffusion Model.” IEEE Transactions on Biomedical Engineering (IEEE TBME), 2026. DOI 10.1109/TBME.2026.3740193. Prefetched full text https://arxiv.org/pdf/2508.20705v5.pdf (14 pages including supplement). Official https://github.com/wangsc18/eegdm at verified HEAD 905f73db82d447555aba4e50eabba7496c169df9. Read-only links here point at the seed cache. README labels the code research use. No separate license file in this checkout. Review redistribution rights before external release.

|Paper|Official implementation and scope|
|---|---|
|III-A, Fig 1, Table I, IV-B|preprocessing/preprocessing_tueg_for_pretraining.py and preprocessing/preprocessing_tuev.py, train.py:225–246, model.py:17–88. 200 Hz nonoverlapping 200-point patches, time-major then electrode. StandardScaler on transposed patches then IncrementalPCA, inverse in reverse order. Table I and model.py:412–413 use K=20, train.py:237 currently uses 10.|
|III-B, III-C2|Augmentation.py:25–34,46–104, train.py:228–234, EEG_Encoder_ViT.py:26–129, model.py:137–162,277–301. Original, 0.4 s masked (code has ramps) and scaled [0.8,1.2] source views through shared encoder and average. Source ViT enumerates channels first, distinct from target token order.|
|III-C1 Eq 1|diffusion/gaussian_diffusion.py:153–230, diffusion/__init__.py create_diffusion. Gaussian corruption in compact target space.|
|III-C1 Eq 2, III-C3|model.py:98–135,164–201,267–300, diffusion/gaussian_diffusion.py:232–344. Timestep plus pooled condition drives adaptive normalization, residual gates and split noise/variance heads. Reverse mean from epsilon estimate and posterior coefficients.|
|III-C1 Eqs 3–5|diffusion/gaussian_diffusion.py:682–788 training_losses and _vb_terms_bpd, train.py:246 onward. Joint noise MSE plus variational term with detached mean on variance branch.|
|III-C1 Eq 6, IV-C Table VIII, supplement D Fig 4|generation/generate_synthetic_data.py:404–459, model.py:63–88. Conditional latent sampling, inverse PCA and scaler. Waveform and spectral reconstruction.|
|IV-A–D, Tables II–IX, supplement A–E|finetune/Encoder_finetune.py, finetune/finetune_tuab.py, finetune/finetune_shumi.py, finetune/finetune_cldrive.py, finetune/finetune_seedvii.py, finetune/run_dmer_finetuning.py, linear_probing/, visualization/tsne_tuev_diagnosis.py. Event imbalance, abnormality, imagery, load and two emotion tasks, PCA and augmentation ablation.|

## Selected mechanism

The benchmark exercises conditional single-time denoising and calibrated reconstruction, not the 4-A100 pretraining experiment or classification. It retains the repository's actual patch codec and Gaussian diffusion engine. An independent calibration block supplies the temporal basis to avoid clean-target leakage. Physical scale replaces unknown target standardization. A compact statistical encoder and conditional noise predictor replace learned weights. The observation and duration laws, uncertainty extension, phantom metrics and engineering invariants are benchmark additions. No patient data, medical decision thresholds or clinical safety guarantees are supplied in the paper. CPU feasibility follows from small patch matrices, supplied calibration and a finite latent model. No training or checkpoint dependency.

## Round 1 extension

Verified the linked checkout at the same HEAD. In this round the hidden simulator actually invokes PCAEmbedder.pca_encoder on a separate bank of 8 × 1600 calibration samples, GaussianDiffusion.q_sample on the clean compact target, engine.reverse through GaussianDiffusion.p_mean_variance and PCAEmbedder.inv_pca_decoder for scoring. The benchmark fixes intercept and scale on physical reconstruction and uses the paper's 20-component setting. The two persistent extension workers retain the original record and patch order. The contract's motion transfer, dual renewals, relay, receiver outages, clock and covariance tasks are new phantom physics and engineering checks. These are synthetic stress exposures, with no claim of clinical calibration or deployment safety.

## Round 2 grounding

I checked the same upstream revision again. The patching and inverse methods in the public PCAEmbedder adapt the functions in model.py. The forward corruption and unclipped reverse prediction use the diffusion source listed above. Exact AST checks for shared method bodies are in check_grounding.py. Hidden recordings still pass through the upstream PCA calibration, diffusion draw, reverse process and voltage reconstruction. We retain the paper's masked and amplitude-scaled multiview conditioning problem and test a compact implementation in two separate processes.

The correlated differential and overload monitors, age-dependent recovery, one-way backup lead switch and digital error model are new synthetic acquisition stressors. They test uncertainty about electrode routing during reconstruction. They are neither upstream hardware claims nor a protocol for patient care. The source repository's redistribution caveat above continues to apply.
