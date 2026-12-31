# Private source record

Chengbo Wang, Jiacheng Yu, Linjie Bian, Ming Qi, Xiaosheng Liu, Tongtong Che, Jichang Zhang, Shuyu Li, Shaoli Song and Xiuying Wang. “Heterogeneity-Adaptive Diffusion Schrödinger Bridge for PET-Guided Whole-Body MRI Translation.” MICCAI 2026 (acceptance stated in official README). arXiv:2607.07401v1, 8 July 2026. https://arxiv.org/pdf/2607.07401v1.pdf . No DOI in seed.
Official source https://github.com/xyw-medical-research/hadsb at 9c56e20d0789729d6e91a956ab15426ce4a85e72 (git HEAD verified). Read the ten-page local text and inspected the pinned checkout through symlinks. No repair reports present.

| Paper | Pinned implementation | Scope |
|---|---|---|
| §2.1 (1–2), Fig. 1, §3 symmetric schedule | hadsb/diffusion.py:146–178,338–399 and hadsb/runner_medical.py:65–70, construction in MedicalRunner.__init__ | Zero drift discrete Gaussian product coefficients, q_sample and forward standard deviations. Code uses x0=T2 and x1=LAVA. Continuous SDE is motivation. |
| §2.1 (3) | hadsb/runner_medical.py:434–450,996–1002 | Recover the standardized residual at a noisy interior time and convert with compute_pred_x0. |
| §2.2 (4–5) | hadsb/semantic_embedding.py BodyPartEmbedding and OrganEmbedding, hadsb/network_medical_crossattn.py:690–724, VLM-pipeline/pipeline.py | Body/organ context supplied as IDs and multi-hot phantom labels. No text encoder or learned organ attention required. |
| §2.3 (6–7) | hadsb/diffusion.py:17–144 PETNoiseModulator and :338–369, hadsb/runner_medical.py:403–437 | Actual convolutions, group normalization, FiLM, bounded noise scale and modulated Gaussian corruption. Fixed calibration replaces training. |
| §2.4 (8) | guided_diffusion/cross_attention.py SpatialCrossAttentionBlock._forward:250–305, hadsb/network_medical_crossattn.py:65–224,757–806 | PET-conditioned reverse inference is open for implementation. No claim of using the learned U-Net or reproducing its attention weights. |
| §3 Tables 1–2 and Figs. 2–3 | dataset/medical.py, hadsb/runner_medical.py validate/sample, visualization/medical_viz.py | Stratified anatomy and lesion evaluation motivate separate endpoint and regional errors. Paper uses 204 training and 42 test subjects, with 526 pathological slices evaluated separately. No supplied clinical safety limits, model weights, patient data or standalone paper evaluation. |

This is an offline inverse problem at the paper's training interface, not de novo clinical synthesis. The coil correction, confounders, phantoms and engineering limits are benchmark additions. Retain NVIDIA notices and complete LICENSES/PROJECT_LICENSE for noncommercial research/evaluation.
