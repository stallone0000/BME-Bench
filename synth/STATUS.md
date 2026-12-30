# DGX Spark BME-Bench-40 并行合成实时看板 (2026-12-30T15:47:13+00:00)

- **状态**: TARGET COMPLETE
- **进度**: 已定稿 **`40 / 40`** | 在途 **`11`** | 跳过/阻塞 `77` | 失败 `2` | 剩余候选种子 `1623`
- **rPPG 进度**: 已定稿 **`4`** | 在途 **`0`** (目标 `3–4` 道分散在适配主题)
- **并发**: 在跑合成 (`A/B/C`) **`3`** | 在跑 Harbor (`preflight` / `gpt-6.2-sol medium`) **`0`**
- **Codex 账号额度**: `shiqilong`: 25.0% used (rem 75.0%, cap 88.0%) | `zhousongtang`: 90.0% used (rem 10.0%, cap 90.0%)
- **宿主机水位**: `MemAvailable = 110.1 GiB`, `DiskFree = 2420.5 GiB`, `load = 5.96/15.43`
- **已完成角色计数**: `{'A-new': 152, 'B': 357, 'A-repair': 124, 'C-review': 229, 'harbor-preflight-ok': 208, 'B-repair': 22, 'harbor-sol62m-attempt': 211, 'A-harden-r1': 74, 'C-final': 44, 'A-harden-r2': 50, 'B-harbor-adapt': 1}`

## 按 10 个 IEEE EMBC 2025 官方主题均衡统计（目标每主题 4 题）
| Theme | 定稿 | 在途 | 跳过/阻塞 | 队列余量 |
|---|---:|---:|---:|---:|
| `T01_BSP` | 4 | 0 | 5 | 73 |
| `T02_BIIP_TECH` | 4 | 0 | 1 | 197 |
| `T03_MIC` | 4 | 0 | 9 | 684 |
| `T05_CSB` | 4 | 11 | 28 | 318 |
| `T06_CPS` | 4 | 0 | 4 | 19 |
| `T07_NRE` | 4 | 0 | 5 | 68 |
| `T08_BSWS` | 4 | 0 | 3 | 23 |
| `T09_BRB` | 4 | 0 | 2 | 49 |
| `T10_TDST` | 4 | 0 | 7 | 17 |
| `T11_BHI` | 4 | 0 | 15 | 175 |

## 当前在途与定稿任务明细
- `bme-101-cvpr-phase-net-physics-grounded-ha` [rPPG] [`neuro-signal` / `T01_BSP`] state=`FINALIZED` r=`0` c=`96` CVPR 2026 repo=`https://github.com/alex036225/phasenet`
- `bme-102-miccai-fusion-e2pulse-a-multimodal` [rPPG] [`imaging-gpu` / `T02_BIIP_TECH`] state=`FINALIZED` r=`0` c=`100` MICCAI 2026 repo=`https://github.com/fengqianiqan/fusion_e2pulse`
- `bme-103-ieeetpami-physmle-generalizable-an` [rPPG] [`physics-robotics` / `T06_CPS`] state=`BLOCKED` r=`0` c=`None` IEEE TPAMI 2025 repo=`https://github.com/wjulyw/physmle`
- `bme-104-ieeetmi-landmark-free-preoperative` [`imaging-gpu` / `T03_MIC`] state=`BLOCKED` r=`2` c=`98` IEEE TMI 2025 repo=`https://github.com/junzastar/self-p2ir`
- `bme-105-nature-scalable-near-real-time-bay` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`0` c=`None` Nature 2026 repo=`https://github.com/broadinstitute/delphy`
- `bme-106-journalofneu-e-sort-empowering-end` [`neuro-signal` / `T07_NRE`] state=`FINALIZED` r=`0` c=`100` Journal of Neural Engineering 2025 repo=`https://github.com/lucashancef/e-sort`
- `bme-107-icra-ms-rppg-multi-spectral-state` [rPPG] [`neuro-signal` / `T08_BSWS`] state=`BLOCKED` r=`0` c=`None` ICRA 2026 repo=`https://github.com/ziiho08/ms-rppg`
- `bme-108-ieeetmi-boundary-constraint-free-b` [`physics-robotics` / `T09_BRB`] state=`BLOCKED` r=`0` c=`None` IEEE TMI 2025 repo=`https://github.com/zixinyang9109/bcf-fem`
- `bme-109-physicsinmed-proton-arc-therapy-pl` [`physics-robotics` / `T10_TDST`] state=`FINALIZED` r=`0` c=`98` Physics in Medicine & Biology 2025 repo=`https://github.com/raysearchlabs/arctrajectoryoptimizationmethod`
- `bme-110-naturemedici-a-reasoning-large-lan` [`neuro-signal` / `T11_BHI`] state=`BLOCKED` r=`0` c=`None` Nature Medicine 2026 repo=`https://github.com/sczzz3/radar`
- `bme-111-ieeetmi-cross-distribution-diffusi` [`imaging-gpu` / `T02_BIIP_TECH`] state=`BLOCKED` r=`1` c=`96` IEEE TMI 2026 repo=`https://github.com/graeme-lee/cdpir`
- `bme-112-medicalimage-modetv2-gpu-accelerat` [`imaging-gpu` / `T03_MIC`] state=`BLOCKED` r=`0` c=`None` Medical Image Analysis 2025 repo=`https://github.com/zax130/modetv2`
- `bme-113-cell-perturb-multimodal-a-platform` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`0` c=`94` Cell 2025 repo=`https://github.com/weallen/invivomultimodalperturbation`
- `bme-114-ieeetmi-morphinet-a-graph-subdivis` [`physics-robotics` / `T06_CPS`] state=`BLOCKED` r=`0` c=`None` IEEE TMI 2026 repo=`https://github.com/malikteng/morphinetv2`
- `bme-115-ieeejbhi-dbconformer-dual-branch-c` [`neuro-signal` / `T07_NRE`] state=`BLOCKED` r=`1` c=`100` IEEE JBHI 2025 repo=`https://github.com/wzwvv/dbconformer`
- `bme-116-naturemedici-a-clinical-multimodal` [`neuro-signal` / `T11_BHI`] state=`BLOCKED` r=`0` c=`None` Nature Medicine 2026 repo=`https://github.com/baiyang4/evlf`
- `bme-117-npjdigitalme-braincsd-a-hierarchic` [`neuro-signal` / `T11_BHI`] state=`BLOCKED` r=`2` c=`96` npj Digital Medicine 2026 repo=`https://github.com/sxr3015/braincsd`
- `bme-118-icra-a-synergistic-framework-for-l` [`physics-robotics` / `T09_BRB`] state=`FINALIZED` r=`2` c=`96` ICRA 2025 repo=`https://github.com/sirglab/wholebodycontrol_ctr`
- `bme-119-physicsinmed-decoding-the-chemistr` [`physics-robotics` / `T10_TDST`] state=`BLOCKED` r=`0` c=`None` Physics in Medicine & Biology 2025 repo=`https://github.com/rtonneau/radiopyo`
- `bme-120-ieeejbhi-codephys-robust-video-bas` [rPPG] [`neuro-signal` / `T01_BSP`] state=`FINALIZED` r=`1` c=`100` IEEE JBHI 2025 repo=`https://github.com/xjtucsy/codephys`
- `bme-121-biomechanics-a-biphasic-modeling-f` [`physics-robotics` / `T06_CPS`] state=`FINALIZED` r=`1` c=`96` Biomechanics and Modeling in Mechanobiology 2026 repo=`https://github.com/oubiomechlab/axisymmetricbiphasicmodeling`
- `bme-122-neurips-4d-point-splatting-for-mmw` [`neuro-signal` / `T08_BSWS`] state=`BLOCKED` r=`0` c=`None` NeurIPS 2026 repo=`https://github.com/adnan-armouti/3d-point-splatting`
- `bme-123-ieeetmc-radarode-an-ode-embedded-d` [`neuro-signal` / `T08_BSWS`] state=`BLOCKED` r=`2` c=`96` IEEE TMC 2025 repo=`https://github.com/zyy0844/radarode-mtl`
- `bme-124-iros-cressim-mpm-a-material-point` [`physics-robotics` / `T09_BRB`] state=`FINALIZED` r=`2` c=`96` IROS 2025 repo=`https://github.com/yafei-ou/cressim-mpm`
- `bme-125-medicalimage-beyond-the-lumir-chal` [`imaging-gpu` / `T03_MIC`] state=`BLOCKED` r=`0` c=`None` Medical Image Analysis 2026 repo=`https://github.com/jhu-medimage-reg/lumir_l2r`
- `bme-126-npjdigitalme-rapid-prediction-of-c` [`physics-robotics` / `T06_CPS`] state=`FINALIZED` r=`1` c=`96` npj Digital Medicine 2026 repo=`https://github.com/ehsanngh/deepcardiosim`
- `bme-127-npjdigitalme-bridging-data-gaps-of` [`neuro-signal` / `T11_BHI`] state=`FINALIZED` r=`1` c=`100` npj Digital Medicine 2026 repo=`https://github.com/jasonzuu/knowrare`
- `bme-128-iccv-egoppg-heart-rate-estimation` [rPPG] [`neuro-signal` / `T08_BSWS`] state=`FINALIZED` r=`0` c=`96` ICCV 2025 repo=`https://github.com/eth-siplab/egoppg`
- `bme-129-recomb-hierarchical-spatio-tempora` [`neuro-signal` / `T01_BSP`] state=`BLOCKED` r=`0` c=`None` RECOMB 2025 repo=`https://github.com/yuxiangwei0808/functionalmamba`
- `bme-130-nature-human-de-novo-mutation-rate` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`2` c=`96` Nature 2025 repo=`https://github.com/platinum-pedigree-consortium/platinum-pedigree-inheritance`
- `bme-131-physicsinmed-dp-mdm-detail-preserv` [`imaging-gpu` / `T02_BIIP_TECH`] state=`FINALIZED` r=`1` c=`98` Physics in Medicine & Biology 2025 repo=`https://github.com/yqx7150/dp-mdm`
- `bme-132-medicalphysi-compressed-radiothera` [`physics-robotics` / `T10_TDST`] state=`BLOCKED` r=`1` c=`96` Medical Physics 2025 repo=`https://github.com/portpy-project/compressrtp`
- `bme-133-bioinformati-fast-genomic-read-ali` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`0` c=`None` Bioinformatics 2026 repo=`https://github.com/lh3/minibwa`
- `bme-134-ieeetmi-from-slice-to-sequence-aut` [`imaging-gpu` / `T03_MIC`] state=`BLOCKED` r=`0` c=`None` IEEE TMI 2026 repo=`https://github.com/alibaba-damo-academy/ln-tracker`
- `bme-135-journalofbio-a-predictive-simulati` [`physics-robotics` / `T09_BRB`] state=`BLOCKED` r=`0` c=`None` Journal of Biomechanics 2026 repo=`https://github.com/kuleuvenneuromechanics/predsim`
- `bme-136-ieeeacmtcbb-gpupairhmm-high-speed` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`2` c=`96` IEEE/ACM TCBB 2026 repo=`https://github.com/asbschmidt/gpupairhmm`
- `bme-137-miccai-hemopic-a-physics-informed` [`physics-robotics` / `T06_CPS`] state=`BLOCKED` r=`0` c=`None` MICCAI 2026 repo=`https://github.com/jhuldr/hemopic`
- `bme-138-ieeetnsre-eeg2gait-a-hierarchical` [`neuro-signal` / `T07_NRE`] state=`FINALIZED` r=`2` c=`97` IEEE TNSRE 2025 repo=`https://github.com/nghanwei/eeg2gait`
- `bme-139-miccai-distilling-temporal-coheren` [`imaging-gpu` / `T03_MIC`] state=`FINALIZED` r=`1` c=`96` MICCAI 2026 repo=`https://github.com/dydevelop/dtc-trus`
- `bme-140-iros-cr-solver-gpu-accelerated-kin` [`physics-robotics` / `T09_BRB`] state=`FINALIZED` r=`0` c=`96` IROS 2026 repo=`https://github.com/noietch/cr-solver`
- `bme-141-ieeetmi-fedlppa-learning-personali` [`imaging-gpu` / `T03_MIC`] state=`FINALIZED` r=`0` c=`96` IEEE TMI 2025 repo=`https://github.com/llmir/fedlppa`
- `bme-142-naturebiomed-towards-a-general-pur` [`neuro-signal` / `T07_NRE`] state=`BLOCKED` r=`2` c=`96` Nature Biomedical Engineering 2026 repo=`https://github.com/cuhk-aim-group/neurostorm`
- `bme-143-iclr-bw-glyco-physiology-first-cau` [`physics-robotics` / `T10_TDST`] state=`FINALIZED` r=`1` c=`97` ICLR 2026 repo=`https://github.com/c1theo/bw-glyco`
- `bme-144-bioinformati-souporcell3-robust-de` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`2` c=`97` Bioinformatics 2026 repo=`https://github.com/wheaton5/souporcell`
- `bme-145-npjdigitalme-bcgnet-an-ai-model-tr` [`neuro-signal` / `T08_BSWS`] state=`FINALIZED` r=`0` c=`95` npj Digital Medicine 2026 repo=`https://github.com/fiveseasonsmedical/bcgnet`
- `bme-146-ieeejbhi-automated-ensemble-multim` [`neuro-signal` / `T11_BHI`] state=`BLOCKED` r=`2` c=`96` IEEE JBHI 2025 repo=`https://github.com/vanderschaarlab/autoprognosis-multimodal`
- `bme-147-ieeetbme-integrating-machine-learn` [`physics-robotics` / `T09_BRB`] state=`FINALIZED` r=`0` c=`96` IEEE TBME 2026 repo=`https://github.com/utahmobl/opencap-processing-grf`
- `bme-148-miccai-surgtpgs-semantic-3d-surgic` [`imaging-gpu` / `T03_MIC`] state=`FAILED` r=`0` c=`None` MICCAI 2025 repo=`https://github.com/lastbasket/surgtpgs`
- `bme-149-bioinformati-af3complex-yields-imp` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`0` c=`None` Bioinformatics 2025 repo=`https://github.com/jfeldman34/af3complex`
- `bme-150-naturemachin-map-a-knowledge-drive` [`physics-robotics` / `T10_TDST`] state=`BLOCKED` r=`0` c=`None` Nature Machine Intelligence 2026 repo=`https://github.com/magic-ai4med/map`
- `bme-151-naturecommun-a-physics-informed-ei` [`physics-robotics` / `T06_CPS`] state=`BLOCKED` r=`0` c=`None` Nature Communications 2026 repo=`https://github.com/medunigraz/pie-model-experiments`
- `bme-152-neurips-qoq-med-building-multimoda` [`neuro-signal` / `T11_BHI`] state=`BLOCKED` r=`0` c=`None` NeurIPS 2025 repo=`https://github.com/ddvd233/qoq_med`
- `bme-153-genomeresear-scistree2-enables-lar` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`2` c=`96` Genome Research 2025 repo=`https://github.com/yufengwudcs/scistree2`
- `bme-154-miccai-physiology-and-anatomy-awar` [`physics-robotics` / `T06_CPS`] state=`FINALIZED` r=`0` c=`96` MICCAI 2026 repo=`https://github.com/wangmengxiao319/paa-net-cardiac-digital-twin`
- `bme-155-naturemachin-empowering-biomedical` [`neuro-signal` / `T11_BHI`] state=`BLOCKED` r=`0` c=`None` Nature Machine Intelligence 2026 repo=`https://github.com/ryanwangzf/biodsa`
- `bme-156-miccai-doserad2026-task-3-proton-d` [`physics-robotics` / `T10_TDST`] state=`FAILED` r=`0` c=`None` MICCAI 2026 repo=`https://github.com/maximfyn/beamlet-frame-proton-dose`
- `bme-157-jamia-real-world-federated-learnin` [`neuro-signal` / `T11_BHI`] state=`FINALIZED` r=`1` c=`96` JAMIA 2025 repo=`https://github.com/kaapana/kaapana`
- `bme-158-miccai-digs-dynamic-cbct-reconstru` [`imaging-gpu` / `T02_BIIP_TECH`] state=`SHELVED_THEME_FULL` r=`2` c=`95` MICCAI 2025 repo=`https://github.com/yuliang-huang/digs`
- `bme-159-npjdigitalme-benchecg-and-xecg-a-b` [`neuro-signal` / `T01_BSP`] state=`BLOCKED` r=`0` c=`None` npj Digital Medicine 2026 repo=`https://github.com/dlaskalab/bench-xecg`
- `bme-160-miccai-hwa-unetr-hierarchical-wind` [`imaging-gpu` / `T03_MIC`] state=`BLOCKED` r=`0` c=`None` MICCAI 2025 repo=`https://github.com/jeming-creater/hwa-unetr`
- `bme-161-iclr-se-diff-simulator-and-experie` [`neuro-signal` / `T01_BSP`] state=`BLOCKED` r=`2` c=`96` ICLR 2026 repo=`https://github.com/ignite-abd/se-diff`
- `bme-162-naturecommun-rbm20-isoform-regulat` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`0` c=`None` Nature Communications 2026 repo=`https://github.com/freebayes/freebayes`
- `bme-163-nature-telomere-to-telomere-assemb` [`compbio-gpu` / `T05_CSB`] state=`FINALIZED` r=`0` c=`96` Nature 2026 repo=`https://github.com/lbcb-sci/herro`
- `bme-164-iclr-a-cognitive-process-inspired` [`neuro-signal` / `T07_NRE`] state=`BLOCKED` r=`0` c=`None` ICLR 2026 repo=`https://github.com/xmed-lab/vcflow`
- `bme-165-miccai-dyna3dgr-4d-cardiac-motion` [`imaging-gpu` / `T03_MIC`] state=`BLOCKED` r=`2` c=`97` MICCAI 2025 repo=`https://github.com/windrise/dyna3dgr`
- `bme-166-neurips-mage-towards-generalizable` [`neuro-signal` / `T07_NRE`] state=`FINALIZED` r=`2` c=`97` NeurIPS 2026 repo=`https://github.com/kietdoan/mage`
- `bme-167-physicsinmed-magnet-free-proton-th` [`physics-robotics` / `T10_TDST`] state=`BLOCKED` r=`2` c=`96` Physics in Medicine & Biology 2026 repo=`https://github.com/nairvonmuehlenen/4d_protontherapy_treatmentplanning`
- `bme-168-miccai-tfusoperator-operator-learn` [`physics-robotics` / `T10_TDST`] state=`BLOCKED` r=`2` c=`99` MICCAI 2026 repo=`https://github.com/cmme-lab/tfusoperator`
- `bme-169-npjdigitalme-echograph-system-for` [`neuro-signal` / `T11_BHI`] state=`BLOCKED` r=`2` c=`98` npj Digital Medicine 2025 repo=`https://github.com/stanford-aimi/radgraph`
- `bme-170-cvpr-tell2adapt-a-unified-framewor` [`imaging-gpu` / `T03_MIC`] state=`FINALIZED` r=`1` c=`96` CVPR 2026 repo=`https://github.com/derekshiii/tell2adapt`
- `bme-171-ieeetmi-spirit-diffusion-self-cons` [`imaging-gpu` / `T02_BIIP_TECH`] state=`FINALIZED` r=`0` c=`96` IEEE TMI 2025 repo=`https://github.com/zhyjsiat/spirit-diffusion`
- `bme-172-ieeetbme-tinymyo-a-tiny-foundation` [`neuro-signal` / `T08_BSWS`] state=`FINALIZED` r=`0` c=`94` IEEE TBME 2026 repo=`https://github.com/pulp-bio/biofoundation`
- `bme-173-naturemachin-versatile-cardiovascu` [`neuro-signal` / `T01_BSP`] state=`BLOCKED` r=`2` c=`97` Nature Machine Intelligence 2025 repo=`https://github.com/thu-ml/unicardio`
- `bme-174-medicalimage-harnessing-12-lead-ec` [`physics-robotics` / `T06_CPS`] state=`FINALIZED` r=`0` c=`96` Medical Image Analysis 2025 repo=`https://github.com/juliacamps/cardiac-digital-twin`
- `bme-175-naturecommun-high-resolution-detec` [`compbio-gpu` / `T05_CSB`] state=`FINALIZED` r=`0` c=`98` Nature Communications 2025 repo=`https://github.com/parklab/hiscanner`
- `bme-176-iclr-autoregressive-visual-decodin` [`neuro-signal` / `T07_NRE`] state=`BLOCKED` r=`2` c=`97` ICLR 2026 repo=`https://github.com/ddicee/avde`
- `bme-177-icml-ecg-r1-protocol-guided-and-mo` [`neuro-signal` / `T11_BHI`] state=`BLOCKED` r=`0` c=`None` ICML 2026 repo=`https://github.com/pkudigitalhealth/ecg-r1`
- `bme-178-npjdigitalme-identification-of-dig` [`neuro-signal` / `T11_BHI`] state=`FINALIZED` r=`0` c=`96` npj Digital Medicine 2025 repo=`https://github.com/beards-lab/triseg-digital-twins`
- `bme-179-miccai-psct-net-geometry-aware-ped` [`imaging-gpu` / `T02_BIIP_TECH`] state=`FINALIZED` r=`0` c=`97` MICCAI 2026 repo=`https://github.com/dydevelop/psct-net`
- `bme-180-naturemachin-cardiac-health-assess` [`neuro-signal` / `T08_BSWS`] state=`SHELVED_THEME_FULL` r=`1` c=`96` Nature Machine Intelligence 2026 repo=`https://github.com/guxiao0822/cardiac-sensing-fm`
- `bme-181-ieeetbme-eegdm-learning-eeg-repres` [`neuro-signal` / `T01_BSP`] state=`BLOCKED` r=`2` c=`96` IEEE TBME 2026 repo=`https://github.com/wangsc18/eegdm`
- `bme-182-neurips-from-heartbeat-to-cardioch` [`physics-robotics` / `T06_CPS`] state=`SHELVED_THEME_FULL` r=`2` c=`97` NeurIPS 2026 repo=`https://github.com/chrisa142857/time2track`
- `bme-183-icml-safety-generalization-under-d` [`physics-robotics` / `T10_TDST`] state=`FINALIZED` r=`0` c=`96` ICML 2026 repo=`https://github.com/safe-autonomy-lab/glucoalg`
- `bme-184-miccai-dino-u-net-exploiting-high` [`imaging-gpu` / `T03_MIC`] state=`SHELVED_THEME_FULL` r=`2` c=`96` MICCAI 2026 repo=`https://github.com/yifangao112/dinounet`
- `bme-185-iclr-controllable-sequence-editing` [`neuro-signal` / `T11_BHI`] state=`BLOCKED` r=`2` c=`96` ICLR 2026 repo=`https://github.com/mims-harvard/clef`
- `bme-186-miccai-melon-multimodal-mixture-of` [`neuro-signal` / `T08_BSWS`] state=`FINALIZED` r=`1` c=`96` MICCAI 2025 repo=`https://github.com/iheallab/melon`
- `bme-187-naturemethod-inferring-cancer-type` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`2` c=`98` Nature Methods 2026 repo=`https://github.com/morrislab/metient`
- `bme-188-neurips-more-brain-routed-mixture` [`neuro-signal` / `T07_NRE`] state=`BLOCKED` r=`2` c=`96` NeurIPS 2025 repo=`https://github.com/yuxiangwei0808/more-brain`
- `bme-189-icml-eeg-based-multimodal-learning` [`neuro-signal` / `T01_BSP`] state=`FINALIZED` r=`0` c=`96` ICML 2026 repo=`https://github.com/zhourunhe/eeg-moce`
- `bme-190-npjdigitalme-predict-gbm-a-multice` [`physics-robotics` / `T10_TDST`] state=`FINALIZED` r=`2` c=`96` npj Digital Medicine 2026 repo=`https://github.com/brainlesion/predictgbm`
- `bme-191-miccai-wavedit-distribution-aware` [`imaging-gpu` / `T03_MIC`] state=`BLOCKED` r=`2` c=`96` MICCAI 2026 repo=`https://github.com/sisinflab/wavedit`
- `bme-192-npjdigitalme-meda-pkd-a-dynamic-re` [`neuro-signal` / `T11_BHI`] state=`BLOCKED` r=`0` c=`None` npj Digital Medicine 2026 repo=`https://github.com/nephro-adpkd/meda`
- `bme-193-npjdigitalme-toward-federated-larg` [`neuro-signal` / `T11_BHI`] state=`BLOCKED` r=`0` c=`None` npj Digital Medicine 2026 repo=`https://github.com/yale-bids-chen-lab/fl_llm_med`
- `bme-194-scienceadvan-ai-powered-skin-spect` [`physics-robotics` / `T10_TDST`] state=`SHELVED_THEME_FULL` r=`2` c=`96` Science Advances 2025 repo=`https://github.com/imsy-dkfz/htc`
- `bme-195-naturemethod-tissue-reconstruction` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`2` c=`97` Nature Methods 2026 repo=`https://github.com/mlbio-epfl/luna`
- `bme-196-miccai-radalign-advancing-radiolog` [`neuro-signal` / `T11_BHI`] state=`BLOCKED` r=`0` c=`None` MICCAI 2025 repo=`https://github.com/difeigu/radalign`
- `bme-197-npjdigitalme-actitect-a-generaliza` [`neuro-signal` / `T08_BSWS`] state=`SHELVED_THEME_FULL` r=`0` c=`96` npj Digital Medicine 2026 repo=`https://github.com/bozeklab/actitect`
- `bme-198-miccai-2-tokenizer-differentiable` [`neuro-signal` / `T11_BHI`] state=`SHELVED_THEME_FULL` r=`2` c=`96` MICCAI 2025 repo=`https://github.com/siyou-li/u2tokenizer`
- `bme-199-neurips-coe-agent-co-evolving-pati` [`neuro-signal` / `T11_BHI`] state=`BLOCKED` r=`0` c=`None` NeurIPS 2026 repo=`https://github.com/hotdogisme/coe-agent`
- `bme-200-nature-comprehensive-echocardiogra` [`neuro-signal` / `T11_BHI`] state=`BLOCKED` r=`0` c=`None` Nature 2026 repo=`https://github.com/echonet/echoprime`
- `bme-201-iclr-cbramod-a-criss-cross-brain-f` [`neuro-signal` / `T07_NRE`] state=`FINALIZED` r=`1` c=`97` ICLR 2025 repo=`https://github.com/wjq-learning/cbramod`
- `bme-202-icml-mmedpo-aligning-medical-visio` [`neuro-signal` / `T11_BHI`] state=`BLOCKED` r=`0` c=`None` ICML 2025 repo=`https://github.com/aiming-lab/mmedpo`
- `bme-203-naturemedici-clinical-usability-of` [`neuro-signal` / `T11_BHI`] state=`FINALIZED` r=`1` c=`96` Nature Medicine 2026 repo=`https://github.com/ai-on-laboratory/i3lung_pdss`
- `bme-204-medicalimage-neuralbonereg-an-inst` [`imaging-gpu` / `T03_MIC`] state=`BLOCKED` r=`0` c=`None` Medical Image Analysis 2026 repo=`https://github.com/renlanghuang/castv2`
- `bme-205-medicalimage-temporal-diffusion-br` [`imaging-gpu` / `T03_MIC`] state=`FINALIZED` r=`0` c=`96` Medical Image Analysis 2026 repo=`https://github.com/advanced-ai-in-medicine-and-physics-lab/tdbm`
- `bme-206-neurips-brainpro-process-condition` [`neuro-signal` / `T01_BSP`] state=`SHELVED_THEME_FULL` r=`2` c=`97` NeurIPS 2026 repo=`https://github.com/yi-ding-cs/brainpro`
- `bme-207-bioinformati-megapx-fast-and-space` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`2` c=`97` Bioinformatics 2026 repo=`https://github.com/rki-mf2/megapx`
- `bme-208-neurips-spera-spherical-prior-eeg` [`neuro-signal` / `T01_BSP`] state=`SHELVED_THEME_FULL` r=`1` c=`96` NeurIPS 2026 repo=`https://github.com/sees4321/spera_eeg`
- `bme-209-miccai-precise-as-personalized-rei` [`physics-robotics` / `T10_TDST`] state=`SHELVED_THEME_FULL` r=`2` c=`97` MICCAI 2025 repo=`https://github.com/armin-saadat/precise-as`
- `bme-210-nature-an-icelandic-pangenome-refe` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`2` c=`97` Nature 2026 repo=`https://github.com/decodegenetics/weaver`
- `bme-211-neurips-s-2-m-former-spiking-symme` [`neuro-signal` / `T07_NRE`] state=`SHELVED_THEME_FULL` r=`0` c=`None` NeurIPS 2025 repo=`https://github.com/jackiewang9811/s2m-former`
- `bme-212-ieeetbme-automated-fetal-magnetoca` [`neuro-signal` / `T01_BSP`] state=`FINALIZED` r=`0` c=`96` IEEE TBME 2026 repo=`https://github.com/mli-lab/fetal_magnetocardiography`
- `bme-213-nature-a-universal-log-for-medical` [`neuro-signal` / `T11_BHI`] state=`SHELVED_THEME_FULL` r=`0` c=`None` Nature 2026 repo=`https://github.com/mims-harvard/medlog`
- `bme-214-bioinformati-cabs-flex-standalone` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`2` c=`96` Bioinformatics 2026 repo=`https://github.com/lcbio/cabsflex_standalone`
- `bme-215-neurips-csbrain-a-cross-scale-spat` [`neuro-signal` / `T07_NRE`] state=`SHELVED_THEME_FULL` r=`0` c=`None` NeurIPS 2025 repo=`https://github.com/yuchen2199/csbrain`
- `bme-216-naturecommun-adaptive-riemannian-o` [`imaging-gpu` / `T03_MIC`] state=`SHELVED_THEME_FULL` r=`0` c=`None` Nature Communications 2026 repo=`https://github.com/rohitrango/fireants`
- `bme-217-neurips-brainomni-a-brain-foundati` [`neuro-signal` / `T01_BSP`] state=`SHELVED_THEME_FULL` r=`0` c=`None` NeurIPS 2025 repo=`https://github.com/opentslab/brainomni`
- `bme-218-neurips-conservative-continuous-ti` [`physics-robotics` / `T10_TDST`] state=`BLOCKED` r=`0` c=`None` NeurIPS 2026 repo=`https://github.com/samholt/ode-discovery-for-longitudinal-heterogeneous-treatment-effects-inference`
- `bme-219-physicsinmed-modeling-bilateral-ly` [`physics-robotics` / `T10_TDST`] state=`SHELVED_THEME_FULL` r=`0` c=`None` Physics in Medicine & Biology 2026 repo=`https://github.com/lycosystem/lymph`
- `bme-220-bioinformati-protmamba-a-homology` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`2` c=`96` Bioinformatics 2025 repo=`https://github.com/bitbol-lab/protmamba-ssm`
- `bme-221-neurips-thd-bar-topology-hierarchi` [`neuro-signal` / `T01_BSP`] state=`SHELVED_THEME_FULL` r=`0` c=`None` NeurIPS 2025 repo=`https://github.com/thdbar/thd-bar`
- `bme-222-miccai-synthrct-scalable-condition` [`physics-robotics` / `T10_TDST`] state=`SHELVED_THEME_FULL` r=`0` c=`None` MICCAI 2026 repo=`https://github.com/tomasguija/synthrct`
- `bme-223-naturecommun-cell-cycle-dependent` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`2` c=`97` Nature Communications 2025 repo=`https://github.com/ucl-cssb/cin_sv`
- `bme-224-ieeejbhi-singlem-single-channel-la` [`neuro-signal` / `T01_BSP`] state=`SHELVED_THEME_FULL` r=`0` c=`None` IEEE JBHI 2026 repo=`https://github.com/ttlabtuat/singlem`
- `bme-225-naturemedici-automated-reanalysis` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`2` c=`98` Nature Medicine 2026 repo=`https://github.com/populationgenomics/talos`
- `bme-226-nature-semantic-design-of-function` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`0` c=`None` Nature 2026 repo=`https://github.com/evo-design/evo`
- `bme-227-bioinformati-sawfish-improving-lon` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`2` c=`97` Bioinformatics 2025 repo=`https://github.com/pacificbiosciences/sawfish`
- `bme-228-bioinformati-de-novo-protein-ligan` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`0` c=`None` Bioinformatics 2026 repo=`https://github.com/jakobagamia/ai-mclig`
- `bme-229-naturemethod-nucleotide-transforme` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`2` c=`97` Nature Methods 2025 repo=`https://github.com/instadeepai/nucleotide-transformer`
- `bme-230-naturemethod-squidiff-predicting-c` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`2` c=`97` Nature Methods 2025 repo=`https://github.com/siyuh/squidiff`
- `bme-231-naturecomput-a-computational-appro` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`2` c=`97` Nature Computational Science 2025 repo=`https://github.com/mariasacha/paper_pipeline_hub`
- `bme-232-naturebiotec-inferring-gene-regula` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`2` c=`96` Nature Biotechnology 2025 repo=`https://github.com/durenlab/linger`
- `bme-233-bioinformati-faster-inference-of-c` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`2` c=`97` Bioinformatics 2026 repo=`https://github.com/jthlab/demestats`
- `bme-234-nucleicacids-consequmi-an-error-fr` [`compbio-gpu` / `T05_CSB`] state=`PENDING_A_HARDEN` r=`2` c=`96` Nucleic Acids Research 2025 repo=`https://github.com/nanoporetech/medaka`
- `bme-235-bioinformati-ascend-scalable-two-t` [`compbio-gpu` / `T05_CSB`] state=`PENDING_A_HARDEN` r=`2` c=`96` Bioinformatics 2026 repo=`https://github.com/sparkailab/ascend`
- `bme-236-bioinformati-molpif-a-parameter-in` [`compbio-gpu` / `T05_CSB`] state=`PENDING_B` r=`2` c=`96` Bioinformatics 2026 repo=`https://github.com/bleach366/molpif`
- `bme-237-ismb-fast-and-scalable-wasserstein` [`compbio-gpu` / `T05_CSB`] state=`PENDING_B` r=`2` c=`96` ISMB 2025 repo=`https://github.com/poseidonchan/w1ot`
- `bme-238-naturecommun-multi-modal-diffusion` [`compbio-gpu` / `T05_CSB`] state=`FINALIZED` r=`2` c=`96` Nature Communications 2026 repo=`https://github.com/eperluo/scdiffusion-x`
- `bme-239-naturecommun-a-spatial-long-read-a` [`compbio-gpu` / `T05_CSB`] state=`PENDING_B` r=`2` c=`97` Nature Communications 2025 repo=`https://github.com/algbio/spl-isoquant`
- `bme-240-naturecommun-de-novo-design-of-epi` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`0` c=`None` Nature Communications 2025 repo=`https://github.com/tencentai4s/tfold`
- `bme-241-iclr-unified-biomolecular-trajecto` [`compbio-gpu` / `T05_CSB`] state=`RUNNING_PENDING_B` r=`1` c=`96` ICLR 2026 repo=`https://github.com/yaledeus/pvb`
- `bme-242-icml-switchcraft-a-programmatic-fr` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`0` c=`None` ICML 2026 repo=`https://github.com/bjing2016/switchcraft`
- `bme-243-naturemethod-opendvp-an-experiment` [`compbio-gpu` / `T05_CSB`] state=`FINALIZED` r=`0` c=`96` Nature Methods 2026 repo=`https://github.com/coscialab/opendvp`
- `bme-244-neurips-sctrilemma-balancing-ident` [`compbio-gpu` / `T05_CSB`] state=`PENDING_A_HARDEN` r=`1` c=`96` NeurIPS 2026 repo=`https://github.com/yunhak0/sctrilemma`
- `bme-245-pnas-stim1-transmembrane-helix-dim` [`compbio-gpu` / `T05_CSB`] state=`PENDING_A_REPAIR` r=`1` c=`95` PNAS 2025 repo=`https://github.com/bio-phys/aimmd`
- `bme-246-icml-scalable-single-cell-gene-exp` [`compbio-gpu` / `T05_CSB`] state=`RUNNING_PENDING_B` r=`1` c=`96` ICML 2026 repo=`https://github.com/czi-ai/scldm`
- `bme-247-iclr-scalable-spatio-temporal-se-3` [`compbio-gpu` / `T05_CSB`] state=`BLOCKED` r=`0` c=`None` ICLR 2026 repo=`https://github.com/bjing2016/mdgen`
- `bme-248-neurips-muss-a-multi-scale-and-seq` [`compbio-gpu` / `T05_CSB`] state=`PENDING_B` r=`1` c=`96` NeurIPS 2026 repo=`https://github.com/lotfollahi-lab/muss_neurips26`
- `bme-249-naturecommun-airqtl-dissects-cell` [`compbio-gpu` / `T05_CSB`] state=`RUNNING_PENDING_B` r=`1` c=`96` Nature Communications 2025 repo=`https://github.com/grnlab/airqtl`
