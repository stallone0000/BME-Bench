# Stage 0 source verification

Adnan Armouti, Guanyue Qian and Rajalakshmi Nandakumar. *4D Point Splatting for mmWave Radar Micro-Doppler Differentiable Rendering and Novel Motion Synthesis*. [arXiv:2611.08342v2](https://arxiv.org/pdf/2611.08342.pdf), 22 December 2026. The seed lists NeurIPS 2026 and no DOI. The supplied full text labels itself a preprint. It identifies the NeurIPS 2026 paper by Armouti, Gao and Nandakumar as the separate *3D Point Splatting for mmWave Radar Novel View Synthesis* (lines 1140–1142).

The supplied repository https://github.com/adnan-armouti/3d-point-splatting at verified HEAD `8d9f42596ff7eb2c7918c3faf8ac6e676e761ea7` identifies itself in README.md as the latter paper's code release for six static ColoRadar scenes. The target paper explicitly describes this predecessor's lack of slow time in §§1–2 (paper.txt lines 145–156, 223–228). Its reproducibility statement describes the target release in future tense (lines 1109–1113).

| Target paper operator | Evidence at the pinned commit |
|---|---|
| §3.1 Eqs. (1)–(2), Appendix A.2 Eq. (11), bistatic scattering and polarization | Shared components in `mm3DPS/rasterizer_factorized.py` steps 1–4, `mm3DPS/bsdf_torch.py` and `mm3DPS/cuda/bsdf_forward.cu`. |
| §3.2 static range response, Appendix A.1 Eqs. (7)–(8) | `mm3DPS/psf.py` evaluates the Hann response. `mm3DPS/rasterizer_factorized.py:423–578` deposits complex paths into range bins. |
| §3.2 Eq. (3), Appendix A.3 Eqs. (12)–(16), TDM slot phase, bistatic path rate, mean-removed Doppler response and rate gradient | Missing. `mm3DPS/rasterizer_factorized.py:32–49` takes no velocity or loop timing. `mm3DPS/cuda/scatter_splat.cu:66–110,170–212` has TX × RX × K outputs and range-profile adjoints only. |
| §3.3 Eq. (4), Appendix B.2 Eqs. (17)–(18), joint velocity fitting and global/person Doppler losses | Missing. `mm3DPS/train_frame_nvs.py` runs held-out view fitting. `baselines/dart/adapter/v_ego.py` concerns sensor ego-motion. No articulated velocity fit is present. |
| §4 and Appendix D.1, Eqs. (9)–(10) in A.1 | HuPR and RT-Pose evaluate occupied range–Doppler, gated micro-Doppler spectra, centroid and spread, plus pose transfer and novel motion. `mm3DPS/evaluation/crp_adc_metrics.py` covers static signal metrics. Doppler fields in `mm3DPS/preprocessing/ColoRadar_tools/dataset_loaders.py` are recorded data fields only. |

The intended model assumes one mover, single-bounce paths, fixed within-frame geometry and a bounded correction to camera kinematics. Motion statistics use a 0.15 m/s pose-speed gate. The paper evaluates sensing fidelity and pose estimation without clinical intervention or patient safety endpoints.

**Gate decision** — Missing core source for the target paper. A smaller phantom could reduce the workload but would still require independently supplying the moving-body renderer and its inverse fit. Stopped before authoring or building a task. The prefetched sources remain linked and unmodified.
