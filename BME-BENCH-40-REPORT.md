# BME-Bench-40 v1.0 — Final Release & 10-Gate Audit Report

- **Generated (UTC)**: `2026-12-30T15:50:16.477801+00:00`
- **Audit Verdict**: **PASS (`0` findings across all 40 finalized tasks)**
- **Scale & Taxonomy**: **40 / 40 tasks** = **10 Official IEEE EMBC 2025 Executable Themes × 4 tasks each**
- **Paper Years**: **100% 2025–2026** (`16 × 2025` + `24 × 2026`, zero 2024 exceptions)
- **rPPG Coverage**: **4 / 40** spread across 3 official themes (`T01_BSP` ×2, `T02_BIIP_TECH` ×1, `T08_BSWS` ×1)
- **GPU Tasks**: **3 / 40** (`bme-154`, `bme-163`, `bme-179`, CUDA GB10 verified)
- **Difficulty Gate (`openai/gpt-6.2-sol medium`, Harbor 0.28.0)**: **40 / 40 valid unsolved (`reward=0.0`, `exception=None`)**; Hardening rounds: `R0=22`, `R1=12`, `R2=6`
- **Verifier & Audit Strength**: **40 / 40** Harbor `oracle=1.0`, `nop=0.0`; **`3,120`** total hidden test cases (`12–382`/task); **`4–8`** wrong controls rejected per task; Role C independent audit scores **`94–100`** (median `96`)
- **Day-1 Anonymity & Provenance Hygiene**: **0** leaks (zero paper titles, venues, DOIs, arXiv/GitHub URLs, usernames, hostnames, domestic mirrors, secrets, or dirty archive headers in `tasks/`)

## 1. Distribution by Official IEEE EMBC 2025 Theme

| Theme | Description | Finalized | Tasks |
|---|---|---:|---|
| `T01_BSP` | Biomedical Signal Processing | 4/4 | `bme-101`, `bme-120`, `bme-189`, `bme-212` |
| `T02_BIIP_TECH` | Biomedical Imaging & Image Processing (Acquisition/Recon) | 4/4 | `bme-102`, `bme-131`, `bme-171`, `bme-179` |
| `T03_MIC` | Medical Image Computing (Segmentation/Registration/Analysis) | 4/4 | `bme-139`, `bme-141`, `bme-170`, `bme-205` |
| `T05_CSB` | Computational & Systems Biology / Bioinformatics | 4/4 | `bme-163`, `bme-175`, `bme-238`, `bme-243` |
| `T06_CPS` | Cardiovascular & Respiratory / Physiological Systems Modeling | 4/4 | `bme-121`, `bme-126`, `bme-154`, `bme-174` |
| `T07_NRE` | Neural & Rehabilitation Engineering / BCI | 4/4 | `bme-106`, `bme-138`, `bme-166`, `bme-201` |
| `T08_BSWS` | Biomedical Sensors & Wearable Systems | 4/4 | `bme-128`, `bme-145`, `bme-172`, `bme-186` |
| `T09_BRB` | Biorobotics & Biomechanics | 4/4 | `bme-118`, `bme-124`, `bme-140`, `bme-147` |
| `T10_TDST` | Therapeutic & Diagnostic Systems and Technologies | 4/4 | `bme-109`, `bme-143`, `bme-183`, `bme-190` |
| `T11_BHI` | Biomedical & Health Informatics | 4/4 | `bme-127`, `bme-157`, `bme-178`, `bme-203` |

## 2. Complete 40-Task Catalog

| # | Task ID | Theme | Year | Venue | Stack | GPU | rPPG | Round | Role C | Hidden Cases | sol62m Turns / Time |
|---:|---|---|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | `bme-101-cvpr-phase-net-physics-grounded-ha` | `T01_BSP` | 2026 | CVPR | `neuro-signal` | No | Yes | R0 | 96 | 66 | 98 turns / 974s (0.0) |
| 2 | `bme-102-miccai-fusion-e2pulse-a-multimodal` | `T02_BIIP_TECH` | 2026 | MICCAI | `imaging-gpu` | No | Yes | R0 | 100 | 140 | 98 turns / 919s (0.0) |
| 3 | `bme-106-journalofneu-e-sort-empowering-end` | `T07_NRE` | 2025 | Journal of Neural Engineering | `neuro-signal` | No | No | R0 | 100 | 13 | 99 turns / 1036s (0.0) |
| 4 | `bme-109-physicsinmed-proton-arc-therapy-pl` | `T10_TDST` | 2025 | Physics in Medicine & Biology | `physics-robotics` | No | No | R0 | 98 | 12 | 38 turns / 659s (0.0) |
| 5 | `bme-118-icra-a-synergistic-framework-for-l` | `T09_BRB` | 2025 | ICRA | `physics-robotics` | No | No | R2 | 96 | 23 | 153 turns / 1244s (0.0) |
| 6 | `bme-120-ieeejbhi-codephys-robust-video-bas` | `T01_BSP` | 2025 | IEEE JBHI | `neuro-signal` | No | Yes | R1 | 100 | 46 | 99 turns / 1246s (0.0) |
| 7 | `bme-121-biomechanics-a-biphasic-modeling-f` | `T06_CPS` | 2026 | Biomechanics and Modeling in Mechanobiology | `physics-robotics` | No | No | R1 | 96 | 61 | 86 turns / 869s (0.0) |
| 8 | `bme-124-iros-cressim-mpm-a-material-point` | `T09_BRB` | 2025 | IROS | `physics-robotics` | No | No | R2 | 96 | 40 | 78 turns / 976s (0.0) |
| 9 | `bme-126-npjdigitalme-rapid-prediction-of-c` | `T06_CPS` | 2026 | npj Digital Medicine | `physics-robotics` | No | No | R1 | 96 | 382 | 55 turns / 623s (0.0) |
| 10 | `bme-127-npjdigitalme-bridging-data-gaps-of` | `T11_BHI` | 2026 | npj Digital Medicine | `neuro-signal` | No | No | R1 | 100 | 12 | 55 turns / 601s (0.0) |
| 11 | `bme-128-iccv-egoppg-heart-rate-estimation` | `T08_BSWS` | 2025 | ICCV | `neuro-signal` | No | Yes | R0 | 96 | 167 | 86 turns / 1159s (0.0) |
| 12 | `bme-131-physicsinmed-dp-mdm-detail-preserv` | `T02_BIIP_TECH` | 2025 | Physics in Medicine & Biology | `imaging-gpu` | No | No | R1 | 98 | 62 | 104 turns / 913s (0.0) |
| 13 | `bme-138-ieeetnsre-eeg2gait-a-hierarchical` | `T07_NRE` | 2025 | IEEE TNSRE | `neuro-signal` | No | No | R2 | 97 | 110 | 127 turns / 1351s (0.0) |
| 14 | `bme-139-miccai-distilling-temporal-coheren` | `T03_MIC` | 2026 | MICCAI | `imaging-gpu` | No | No | R1 | 96 | 124 | 72 turns / 839s (0.0) |
| 15 | `bme-140-iros-cr-solver-gpu-accelerated-kin` | `T09_BRB` | 2026 | IROS | `physics-robotics` | No | No | R0 | 96 | 19 | 60 turns / 672s (0.0) |
| 16 | `bme-141-ieeetmi-fedlppa-learning-personali` | `T03_MIC` | 2025 | IEEE TMI | `imaging-gpu` | No | No | R0 | 96 | 51 | 92 turns / 917s (0.0) |
| 17 | `bme-143-iclr-bw-glyco-physiology-first-cau` | `T10_TDST` | 2026 | ICLR | `physics-robotics` | No | No | R1 | 97 | 107 | 152 turns / 1603s (0.0) |
| 18 | `bme-145-npjdigitalme-bcgnet-an-ai-model-tr` | `T08_BSWS` | 2026 | npj Digital Medicine | `neuro-signal` | No | No | R0 | 95 | 105 | 97 turns / 1587s (0.0) |
| 19 | `bme-147-ieeetbme-integrating-machine-learn` | `T09_BRB` | 2026 | IEEE TBME | `physics-robotics` | No | No | R0 | 96 | 31 | 109 turns / 795s (0.0) |
| 20 | `bme-154-miccai-physiology-and-anatomy-awar` | `T06_CPS` | 2026 | MICCAI | `physics-robotics` | Yes | No | R0 | 96 | 21 | 154 turns / 1507s (0.0) |
| 21 | `bme-157-jamia-real-world-federated-learnin` | `T11_BHI` | 2025 | JAMIA | `neuro-signal` | No | No | R1 | 96 | 47 | 121 turns / 1546s (0.0) |
| 22 | `bme-163-nature-telomere-to-telomere-assemb` | `T05_CSB` | 2026 | Nature | `compbio-gpu` | Yes | No | R0 | 96 | 23 | 115 turns / 1764s (0.0) |
| 23 | `bme-166-neurips-mage-towards-generalizable` | `T07_NRE` | 2026 | NeurIPS | `neuro-signal` | No | No | R2 | 97 | 47 | 95 turns / 991s (0.0) |
| 24 | `bme-170-cvpr-tell2adapt-a-unified-framewor` | `T03_MIC` | 2026 | CVPR | `imaging-gpu` | No | No | R1 | 96 | 244 | 55 turns / 679s (0.0) |
| 25 | `bme-171-ieeetmi-spirit-diffusion-self-cons` | `T02_BIIP_TECH` | 2025 | IEEE TMI | `imaging-gpu` | No | No | R0 | 96 | 75 | 74 turns / 892s (0.0) |
| 26 | `bme-172-ieeetbme-tinymyo-a-tiny-foundation` | `T08_BSWS` | 2026 | IEEE TBME | `neuro-signal` | No | No | R0 | 94 | 72 | 59 turns / 961s (0.0) |
| 27 | `bme-174-medicalimage-harnessing-12-lead-ec` | `T06_CPS` | 2025 | Medical Image Analysis | `physics-robotics` | No | No | R0 | 96 | 104 | 72 turns / 878s (0.0) |
| 28 | `bme-175-naturecommun-high-resolution-detec` | `T05_CSB` | 2025 | Nature Communications | `compbio-gpu` | No | No | R0 | 98 | 89 | 101 turns / 1386s (0.0) |
| 29 | `bme-178-npjdigitalme-identification-of-dig` | `T11_BHI` | 2025 | npj Digital Medicine | `neuro-signal` | No | No | R0 | 96 | 81 | 74 turns / 1268s (0.0) |
| 30 | `bme-179-miccai-psct-net-geometry-aware-ped` | `T02_BIIP_TECH` | 2026 | MICCAI | `imaging-gpu` | Yes | No | R0 | 97 | 175 | 65 turns / 913s (0.0) |
| 31 | `bme-183-icml-safety-generalization-under-d` | `T10_TDST` | 2026 | ICML | `physics-robotics` | No | No | R0 | 96 | 40 | 88 turns / 781s (0.0) |
| 32 | `bme-186-miccai-melon-multimodal-mixture-of` | `T08_BSWS` | 2025 | MICCAI | `neuro-signal` | No | No | R1 | 96 | 17 | 119 turns / 1284s (0.0) |
| 33 | `bme-189-icml-eeg-based-multimodal-learning` | `T01_BSP` | 2026 | ICML | `neuro-signal` | No | No | R0 | 96 | 48 | 66 turns / 729s (0.0) |
| 34 | `bme-190-npjdigitalme-predict-gbm-a-multice` | `T10_TDST` | 2026 | npj Digital Medicine | `physics-robotics` | No | No | R2 | 96 | 45 | 69 turns / 865s (0.0) |
| 35 | `bme-201-iclr-cbramod-a-criss-cross-brain-f` | `T07_NRE` | 2025 | ICLR | `neuro-signal` | No | No | R1 | 97 | 92 | 60 turns / 586s (0.0) |
| 36 | `bme-203-naturemedici-clinical-usability-of` | `T11_BHI` | 2026 | Nature Medicine | `neuro-signal` | No | No | R1 | 96 | 46 | 101 turns / 1426s (0.0) |
| 37 | `bme-205-medicalimage-temporal-diffusion-br` | `T03_MIC` | 2026 | Medical Image Analysis | `imaging-gpu` | No | No | R0 | 96 | 82 | 105 turns / 1062s (0.0) |
| 38 | `bme-212-ieeetbme-automated-fetal-magnetoca` | `T01_BSP` | 2026 | IEEE TBME | `neuro-signal` | No | No | R0 | 96 | 106 | 41 turns / 792s (0.0) |
| 39 | `bme-238-naturecommun-multi-modal-diffusion` | `T05_CSB` | 2026 | Nature Communications | `compbio-gpu` | No | No | R2 | 96 | 39 | 58 turns / 595s (0.0) |
| 40 | `bme-243-naturemethod-opendvp-an-experiment` | `T05_CSB` | 2026 | Nature Methods | `compbio-gpu` | No | No | R0 | 96 | 56 | 78 turns / 705s (0.0) |
