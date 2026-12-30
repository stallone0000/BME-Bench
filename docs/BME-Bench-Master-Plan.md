# BME-Bench 整体规划方案（v2.0 · 基于 IEEE EMBS/EMBC 官方分类体系 · 100% 2025–2026 论文）

> **v2.0 修订说明（响应 @stallone 审阅意见）**：
> 1. **论文年份铁律收紧至 100% 2025–2026 年**：彻底移除 v1.0 中的 2024 年补充口子，全部种子论文 **100% 严格限定为 2025–2026 年发表/录用**（显著降低预训练污染，对标 NetBench 时效性标准）。
> 2. **废弃自拟 8 分类，全面改用国际最权威官方分类体系**：梳理了 **IEEE EMBC 2025 官方 12 主题**、**IEEE EMBS 11 个常设技术委员会（TC）**、**BMES 2026 官方 20 Tracks**、**NIH NIBIB 三大官方领域**及**教育部 0831 / 清华 BME 官方方向**；主推直接沿用 **IEEE EMBC 2025 官方技术主题（透明剔除 1 个纯湿实验主题 + 1 个年度特设专题 → 保留 10 个原名官方主题）**，杜绝任何“拍脑袋命名”。

---

## 一、本机配置与 NetBench 流程摸底

### 1. 本机 DGX Spark (`spark-7873`) 硬件与软件现状
| 维度 | 实测配置 | 对 BME-Bench 的关键工程约束 |
|---|---|---|
| **CPU / 架构** | 20 核 **ARM64 (`aarch64`)**（Cortex-X925 + Cortex-A725） | 所有 BME 基础镜像与科学计算/生信/医学影像依赖必须原生支持 `linux/arm64` |
| **GPU / CUDA** | **NVIDIA GB10**（Blackwell `sm_121`），Driver `580.196.07`，**CUDA 13.0** (`nvcc 13.0.88`)，Docker CDI `nvidia.com/gpu=all` 就绪 | 适合原生运行 CUDA 成像重建、生物光子蒙特卡洛、分子/影像 GPU 加速内核 |
| **统一内存** | **121 GiB 统一内存**（CPU/GPU 共享；当前可用 ~105 GiB），Swap 15 GiB | 单任务容器需硬限内存+显存（CPU 题 `<= 4 GiB`，GPU 题 `<= 2–4 GiB`，禁载多 GB 大模型权重），全局 GPU 并发 `<= 2–3` |
| **存储与权限** | `/data/shared` 所在 NVMe 卷共 **3.7 TB（剩余 2.6 TB）**，`zhousongtang` 具备 `labdata` 共享组、`docker`、`sudo` 权限 | 所有种子库、预抓取 PDF/仓库、基础镜像构建目录与评测数据统一放 `/data/shared/benchmarks/bme-bench/` |
| **复用基础设施** | **Harbor `0.28.0`**（`/data/shared/envs/harbor-bench`）、`sse_timing_proxy.py`、`dubias`、`pika`、`tmux-arm64`、`ipv4_shim`、`pdftotext`/`pdfinfo`/`cmake`/`gcc`/`g++` 均已就绪 | 直接复用 NetBench 评测、反换模审计与轨迹工具链；镜像构建走 TUNA / `hf-mirror` / `modelscope` 实现零 JMS 流量 |
| **同机共处状态** | 同机目前有 NetBench Wave-4 评测容器（~13 个容器、~12 个 Docker 网络）在运行 | BME-Bench 容器/镜像统一前缀 `bmebench-*`；全单容器架构（零多余 Docker 网桥）；设 `MemAvailable >= 24 GiB` 与网络数护栏 |
| **Agent CLI 鉴权状态** | **`agy` (`1.6.5`) 已登录可用**（Gemini 周余 88%、Claude/GPT 100%）；**`codex` (`0.180.0`) 已装但未登录**（`~/.codex/auth.json` 缺失） | **待拍板**：Stage A/B/C 合成与 Difficulty Gate 走 `agy` 还是补配 `codex` / API Key |

### 2. NetBench Playbook 六条核心铁律（100% 严格复刻）
1. **100% 2025–2026 论文全文本 + 官方开源仓库强绑定**：绝不凭摘要出题；每题在 `authoring/<tid>/` 下强制落盘 `paper.pdf` + `paper.txt`（>=2,500 字）+ 固定 commit `upstream-repo/`，建立私有 `Paper 章节/公式 ↔ 仓库源码` 映射；`tasks/<tid>/` 零论文出处泄漏。
2. **反玩具拼图 / 反 Kaggle 刷榜铁律**：每题必须运行真实 BME 引擎/物理算子/信号流/控制回路，且**官方上游仓库代码位于关键执行路径上**（`standalone-bypass` 必须 `0.0` 分）。
3. **三权分立 + 盲审 10-Gate**：Role A（出题 + `>=4` 自对抗错解，含强启发式基线）→ 盲审 Role B（不看 `solution/` 独立构建隐藏测试集 + 原生 Harbor `oracle=1.0` / `nop=0.0` + 强基线击杀）→ 独立 Role C（反捷径/公平性/防泄漏审计，>=80 分无缺陷准入）。
4. **「恶魔的低语」难度校准与 Dual-Lock 判分**：12–18 个隐藏退化/临床扰动工况 + 4–6 个竞争性 Pareto 指标，同时锁死**全局汇总 SLO + 单工况最坏上限**，绑定连续轴 Oracle 诚实余量严控 **`15%–24%`**。
5. **前沿 Difficulty Gate 与 `R0→R1→R2` 硬化归档**：被门禁攻破的旧版完整归档至 `easy-pool/`，基于轨迹复盘做实质结构升级（绝不靠单纯收紧常数），最多硬化 2 轮。
6. **Day-1 匿名化门禁**：`task.toml` 统一 `author_name = "BME-Bench"`，所有压缩包 `uid/gid=0/0`、`mtime=0`、`gzip -n`，任务目录零用户名/主机名/国内镜像源字符串，直接复用 `verify_anonymity_gate.py` 适配检查。

---

## 二、官方权威 BME 分类体系调研与选型（零拍脑袋）

我们系统调研了国际与国内最广为认可的 **5 套官方生物医学工程（BME）分类标准**：

| 官方体系 | 权威出处 | 官方结构 | 作为 Agent Benchmark 分类骨架的评估 |
|---|---|---|---|
| **1. IEEE EMBC 2025 官方技术主题（主推）** | 全球最大 BME 学会 **IEEE EMBS** 旗舰年会（第 47 届，2025 哥本哈根，`embs.org`） | **12 个官方 Technical Themes** | **最适合作为 Benchmark 主干**：工程与计算颗粒度最均衡，**把“成像物理技术”和“医学图像计算”自然分开**，同时完整涵盖信号、计算/合成生物、心肺生理、神经康复、可穿戴传感、机器人/生物力学、诊疗技术、健康信息学。透明剔除 1 个湿实验主题 + 1 个年度特设专题，恰好剩 **10 个原名官方主题**！ |
| **2. IEEE EMBS 官方常设技术委员会（备选）** | **IEEE EMBS** 官网常设 **11 个 Technical Committees** (`embs.org`) | BSP, BIIP, BNBM, CPS, NE, BR, WBSS, BHI, TST, TEHI, Standards | 同样高度权威；剔除湿实验（BNBM）、转化公平（TEHI）、标准（Standards）后剩 **8 个官方常设 TC**。缺点是成像物理与影像分析合并在 BIIP，且无独立计算/合成生物学 TC。 |
| **3. BMES 2026 官方 Tracks** | 美国生物医学工程学会 **BMES** 年会（`bmes.org`） | **20 个官方 Tracks**（含大量湿实验如 Biomaterials, Biomanufacturing, Tissue Eng, Immunoengineering, Cancer Tech, Women's Health, Drug Delivery 等） | 偏湿实验/生命科学应用导向，20 个赛道过细且半数以上无法离线 Docker 编译验证，适合作为交叉映射参考而非直接分桶。 |
| **4. NIH NIBIB 官方研究板块** | 美国国立卫生研究院生物医学影像与生物工程研究所（`nibib.nih.gov`） | **3 大资助板块**：Biomedical Imaging Technologies (DAST)、Bioengineering Technologies (DDST)、Health Informatics Technologies (DHIT) | 仅 3 个一级大类过粗，但验证了“成像物理 vs 图像处理/信息学”的官方分界，适合作为二级归组参照。 |
| **5. 教育部 0831 / 清华 BME 官方方向** | 教育部工学一级学科 `0831` / 清华大学生物医学工程学院官网 | 清华四大核心方向：神经工程、医学影像、微纳医学与组织工程、生物医学仪器 | 属于院系学科建设宏观方向（4–5 类），颗粒度较粗，可与 IEEE EMBC 10 主题做多对一映射。 |

---

## 三、推荐方案：严格沿用 IEEE EMBC 2025 官方主题体系（10 个可计算官方主题）

下表完整列出 **IEEE EMBC 2025 全部 12 个官方 Theme 原名** 及纳入/剔除的客观工程依据（100% 透明，零自造类别）：

| EMBC 2025 官方序号 | IEEE EMBC 2025 官方 Theme 原名（附对应 IEEE EMBS TC） | 纳入状态 | 推荐题量（方案 A：30 题 / 方案 B：40 题） | 覆盖的真实 BME 工程/代码方向与核心反捷径难点 | 匹配 ARM64 基础镜像 |
|---|---|---|---:|---|---|
| **Theme 1** | **Biomedical Signal Processing**<br>生物医学信号处理 *(TC: BSP)* | ✅ 纳入 | **3 题** *(或 4 题)* | 多导联 ECG/胎儿 ECG 盲源分离、EEG/EMG 时频反演与伪影消除、多模态生理波形估计；**严格因果在线流式 + 异位/噪声突发工况 + 敏感度/PPV/延迟 Pareto 锁** | `bmebench-base-neuro-signal` |
| **Theme 2** | **Biomedical Imaging Technology**<br>生物医学成像技术 *(TC: BIIP)* | ✅ 纳入 | **3 题** *(或 4 题)* | MRI k-space 欠采样/运动校正重建、低剂量/稀疏角 CT 迭代重建、超声波束成形、PET/光声/超分辨计算显微与组织光子输运（MCX/OCT）；**真实前向/伴随物理算子（含 CUDA）+ 病灶细节/物理残差/显存上限** | `bmebench-base-imaging-gpu` |
| **Theme 3** | **Medical Image Computing**<br>医学图像计算 *(TC: BIIP)* | ✅ 纳入 | **3 题** *(或 4 题)* | 3D/4D 微分同胚非刚性配准、保拓扑 3D 器官/血管分割与网格提取、千兆像素病理 WSI 管线、2D-3D 术中导航配准；**硬锁 Jacobian 零折叠、Betti 拓扑守恒、亚体素 TRE 与 3D 显存约束（拒普通刷 Dice）** | `bmebench-base-imaging-gpu` |
| *Theme 4* | *Tissue Engineering, Biomaterials and Nanotechnology*<br>组织工程、生物材料与纳米技术 *(TC: BNBM)* | ❌ 剔除 | 0 | **客观剔除依据**：主体为湿实验化学合成、纳米加工与体内外支架培养，无法在离线 Docker 容器中确定性编译与验证（纯计算分子/细胞建模归入 Theme 5）。 | — |
| **Theme 5** | **Systems, Computational and Synthetic Biology**<br>系统、计算与合成生物学 *(对标 BMES Comp/Sys Bio)* | ✅ 纳入 | **3 题** *(或 4 题)* | 高通量/长读长测序底层 C++/Rust 内核、空间多组学与单细胞空间解卷积管线、热力学与脱靶约束下的蛋白/RNA/分子生物物理设计（OpenMM/RDKit/ViennaRNA）；**拒调包跑 CSV，硬锁物理能量/脱靶/吞吐与内存上限** | `bmebench-base-compbio-gpu` |
| **Theme 6** | **Cardiopulmonary Systems and Physiology-based Engineering**<br>心肺系统与生理工程 *(TC: CPS)* | ✅ 纳入 | **3 题** *(或 4 题)* | 心血管血流动力学 CFD 与无创 FFR（0D/1D/3D）、心脏电-机耦合反应扩散 PDE、呼吸力学与机械通气生理模型；**真实 PDE/CFD 数值代码库 + 质量/动量守恒、CFL 稳定与未见病理几何泛化** | `bmebench-base-physics-robotics` |
| **Theme 7** | **Brain, Neural and Rehabilitation Engineering**<br>脑、神经与康复工程 *(TC: NE)* | ✅ 纳入 | **3 题** *(或 4 题)* | 高密度电极（Neuropixels）在线脉冲分选与探针漂移追踪、EEG/ECoG/皮层内因果实时 BCI 解码、DBS/TMS/tDCS 神经电场靶点优化、神经假体解码；**因果延迟 + 阻抗漂移 + 电荷密度安全红线（Shannon limit）** | `bmebench-base-neuro-signal` / `imaging-gpu` |
| **Theme 8** | **Wearable Biomedical Sensors, Ubiquitous Computing, and Human-Machine Interfaces**<br>可穿戴生物医学传感、普适计算与人机接口 *(TC: WBSS)* | ✅ 纳入 | **3 题** *(或 4 题)* | 运动鲁棒可穿戴 PPG/IMU/声学/射频无创体征监测、边缘低功耗传感器融合、肌电/触觉人机接口（HMI）实时解算；**有界环形缓冲 + 剧烈运动/导联脱落/低算力硬约束** | `bmebench-base-neuro-signal` |
| **Theme 9** | **Robotics, Biomechanics, Assistive and Augmentative Technologies**<br>机器人、生物力学与辅助增强技术 *(TC: BR)* | ✅ 纳入 | **3 题** *(或 4 题)* | 连续体/肌腱驱动手术机器人运动学与避障规划、软组织超弹性 FEM 形变与穿刺导引、肌肉骨骼逆动力学、康复外骨骼阻抗控制；**组织零穿孔/关节力矩安全红线 + 多步形变耦合** | `bmebench-base-physics-robotics` |
| **Theme 10** | **Therapeutic and Diagnostic Technologies**<br>诊疗系统与治疗技术 *(TC: TST)* | ✅ 纳入 | **3 题** *(或 4 题)* | **闭环生理治疗控制**（人工胰腺胰岛素 MPC、自动麻醉/升压药滴定）、放射治疗剂量物理优化（IMRT/VMAT/质子 DVH）、HIFU/射频消融生物传热仿真、POCT 计算诊断引擎；**药代动力学数小时不可逆滞后 + 低血糖零容忍 / 危及器官剂量红线（天然克制 2-step 近视控制）** | `bmebench-base-physics-robotics` / `imaging-gpu` |
| **Theme 11** | **Biomedical and Health Informatics and Clinical Decision Support Systems**<br>生物医学与健康信息学及临床决策支持 *(TC: BHI)* | ✅ 纳入 | **3 题** *(或 4 题)* | ICU 多模态波形与临床时序数字孪生、抗分布偏移与校准约束的临床决策引擎、DICOM/HL7-FHIR 临床互操作与隐私脱敏/联邦医学系统工程；**严格时间防泄漏 + 假警报/校准误差/隐私合规硬约束** | `bmebench-base-common` / `neuro-signal` |
| *Theme 12* | *Emerging Technologies (Annual Special Track)*<br>年度特设前沿专题 *(如量子生命科学)* | ❌ 剔除 | 0 | **客观剔除依据**：非长期稳定学科主干，且 2025–2026 年可离线验证的成熟工程代码池极小。 | — |
| **合计** | **10 个原名 IEEE EMBC 2025 官方技术主题** | **10 / 12** | **方案 A：30 题 (`10×3`)**<br>**方案 B：40 题 (`10×4`)** | 方案 A 约 `22 CPU + 8 GPU`（更契合“精而不在多”）；方案 B 约 `30 CPU + 10 GPU`（与 NetBench Final-40 `10×4` 完全镜像对齐） | **5 套 ARM64 基础镜像** |

> **备选极简官方口径（方案 C）**：若你希望直接采用 **IEEE EMBS 11 个常设 Technical Committees**（剔除 BNBM / TEHI / Standards），则是 **8 个官方常设 TC × 3 题 = 24 题**（或 `8 × 4 = 32 题`）。但如上表所示，**IEEE EMBC 2025 的 10 个官方主题**在医学成像（重建 vs 计算）与计算生物学上的划分更清晰、且与 NetBench 的 10 子领域结构高度呼应，因此**首推方案 A（`10 × 3 = 30 题`，先做 `Pilot-10` 验质）**！

---

## 四、顶级期刊与顶会白名单（100% 严格限定 2025–2026 年）

### 铁律（硬门禁）
- **发表年份**：**100% 必须为 2025 年或 2026 年**（零例外；剔除所有 2024 年及以前论文）。
- **双通道强核验**：① 本地可落盘合法公开全文 PDF（arXiv / PMC / bioRxiv / medRxiv / 期刊 OA / 作者主页，`>= 6` 页且 `pdftotext` 正文有效）；② 官方 GitHub/GitLab 仓库含实质核心源码且 README 与论文双向印证。
- **种子冗余**：按约 `3×` 冗余预建 **90–120 颗已核验 2025–2026 种子**（每主题 9–12 颗），优中选优合成终版题库。

### 三层顶级 Venue 白名单

| 层级 | 权威期刊 / 顶会名单 | 覆盖主题与筛选规则 |
|---|---|---|
| **Tier 1**<br>CNS 旗舰与顶级大子刊 | **Nature**, **Science**, **Cell**<br>**Nature Biomedical Engineering**, **Nature Methods**, **Nature Biotechnology**, **Nature Machine Intelligence**, **Nature Computational Science**, **Nature Photonics**, **Nature Medicine**, **Science Robotics**, **Science Translational Medicine**<br>*(审慎补充：Nature Communications / Science Advances / PNAS，仅限心肺 CFD/生物力学/光学等主子刊开源较少方向精选高硬核代码仓)* | 覆盖全部 10 个官方主题，优先高代码规范度的方法与工程类大子刊 |
| **Tier 2**<br>BME 细分领域公认头号期刊与顶会（JCR Q1 Top / 领域天花板） | **信号/传感/神经/信息学**：*IEEE TBME* *(EMBS 旗舰)*, *IEEE TNSRE*, *IEEE JBHI*, *Journal of Neural Engineering (JNE)*, *JAMIA*, *npj Digital Medicine*<br>**成像与影像计算**：*IEEE TMI*, *Medical Image Analysis (MedIA)*, *Magnetic Resonance in Medicine (MRM)*, **MICCAI**, **IPMI**, **MIDL** / **ISBI** *(严选重建/系统)*<br>**生物光学与显微**：*Optica*, *Light: Science & Applications*, *Biomedical Optics Express* *(严选物理/重建引擎)*<br>**心肺/生物力学/放疗物理**：*CMAME*, *Biomechanics and Modeling in Mechanobiology*, *Journal of Biomechanics*, *Medical Physics*, *Physics in Medicine & Biology (PMB)*, *ABME*<br>**医疗机器人**：*IEEE T-RO* *(CCF-A/THU-A 级)*, *IJRR*, *IEEE TMRB*, **RSS**, **ICRA**, **IROS**, **CoRL** *(严格限医疗/手术/康复)*<br>**计算与合成生物**：**ISMB** *(THU-A)*, **RECOMB** *(THU-A)*, *Bioinformatics*, *Genome Research*, *Cell Systems*, *Nucleic Acids Research (NAR)*, *IEEE/ACM TCBB* | 精准覆盖 Theme 1–3、5–11 各细分硬核代码库 |
| **Tier 3**<br>计算机 CCF-A / THU-A 顶会中的 BME 硬核系统与算法论文 | **AI/CV（CCF-A/THU-A）**：**NeurIPS**, **ICML**, **ICLR**, **CVPR**, **ICCV**, **SIGGRAPH** *(严禁普通分类/微调刷榜，仅收逆问题、3D 几何/拓扑、神经解码、生物物理与闭环控制)*<br>**移动传感/可穿戴（CCF-A/THU-A）**：**MobiCom**, **MobiSys**, **SenSys**, **UbiComp (IMWUT)** *(Theme 8 可穿戴生理感知与 HMI 的高含金量真系统来源)*<br>**高性能计算/系统（CCF-A/THU-A）**：**SC**, **ASPLOS**, **PPoPP**, **OSDI**, **SOSP** *(Theme 2/5 测序/影像/生物物理高性能 GPU/C++ 内核)* | 复刻 NetBench Wave-11 主题白名单收割，强化真实系统与算力维度 |

---

## 五、5 套原生 ARM64 BME 基础镜像与分阶段里程碑

### 5 套原生 ARM64 基础镜像（`/data/shared/benchmarks/bme-bench/base-images/`，全清华 TUNA 源，0 JMS 流量）
1. `bmebench-base-common:arm64`：Ubuntu 24.04 ARM64 + `gcc/g++/clang/cmake/ninja/rust` + Python 3.12 + `numpy/scipy/numba/pandas/h5py/pytest/fftw3/eigen3/openblas`。
2. `bmebench-base-imaging-gpu:arm64`（Theme 2/3）：`common` + CUDA 13.0 (`nvcc/cuFFT/cuBLAS`) + ARM64 CUDA PyTorch/CuPy + `SimpleITK/nibabel/pydicom/scikit-image/vtk/opencv-headless` + 医学重建工具。
3. `bmebench-base-neuro-signal:arm64`（Theme 1/7/8/11）：`common` + `mne/wfdb/pywavelets/spikeinterface/brian2/scikit-learn` + 嵌入式/实时 C/C++ DSP 工具链。
4. `bmebench-base-physics-robotics:arm64`（Theme 6/9/10）：`common` + `petsc/sundials/sfepy`（或 `fenicsx`）+ `casadi/mujoco/pinocchio/vtk`（构建期实测 ARM64 兼容定版）。
5. `bmebench-base-compbio-gpu:arm64`（Theme 5）：`common` + CUDA 13.0 + `htslib/samtools/pysam/biopython/rdkit/viennarna/openmm/anndata/scanpy` + Rust/C++ 生信编译链。

### 四阶段推进路线图
- **Phase 0（基建 + 100% 2025–2026 种子池）**：建 `/data/shared/benchmarks/bme-bench/`，完成 5 套 ARM64 基础镜像 Harbor 冒烟，收割并核验 **90–120 颗 100% 2025–2026 顶刊/顶会 + 开源仓库种子**，输出种子总表复核。
- **Phase 1（Pilot-10 端到端闭环验证）**：10 个官方主题各精挑 1 题 = **10 题**，完整走完 Stage A → 盲审 Stage B → 独立审计 Stage C → Harbor 10-Gate → 前沿 Difficulty Gate → 硬化（如需）→ 匿名门禁，汇报 Pilot-10 质量报告后再放量。
- **Phase 2（规模化构建终版题库）**：按拍板题量补齐至 **`BME-Bench-30` (`10×3`)** 或 **`BME-Bench-40` (`10×4`)**，全量归档 `easy-pool/` 演化快照。
- **Phase 3（多模型评测与发布）**：`dubias` 防换模预检 + 统一 3h 离线 Terminus-2 + Full-Pika SSE 计时评测 + 匿名发布门禁 + 轨迹站导出。

---

## 六、待 @stallone 拍板确认的 4 项最终决策

1. **官方分类与题量档位**：
   - **主推方案 A**：直接沿用 **IEEE EMBC 2025 官方 10 个可计算主题 × 3 题 = 30 题**（先跑 **Pilot-10** 验质）；
   - **对标方案 B**：**IEEE EMBC 2025 官方 10 个主题 × 4 题 = 40 题**（与 NetBench Final-40 `10×4` 完全镜像）；
   - **备选方案 C**：直接沿用 **IEEE EMBS 8 个常设技术委员会 × 3~4 题 = 24~32 题**。
2. **100% 2025–2026 论文 + 三层顶刊顶会白名单**：已按要求严格锁死 100% 2025–2026 年，白名单范围是否确认？
3. **合成与 Difficulty Gate 通道**：本机当前 `agy` 已登录、`codex` 未登录；Role A/B/C 合成和 Difficulty Gate 门禁分别用哪款模型/通道？
4. **目录与资源共处**：在 `/data/shared/benchmarks/bme-bench/` 独立建仓、镜像前缀 `bmebench-*`，在同机 NetBench 运行期间保守控并发（GPU 容器 `<= 2`），是否同意？
