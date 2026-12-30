# DGX Spark BME-Bench Native ARM64 Base Images (`linux/arm64`)

All 5 shared native ARM64 (`aarch64`) Docker base images for **BME-Bench-40** (10 official IEEE EMBC 2025 themes × 4 tasks) are built on `spark-7873` (NVIDIA GB10, Driver `580.196.07` / CUDA `13.0`, Ubuntu 24.04, Python `3.12.3`) using **Tsinghua TUNA** domestic APT/PyPI mirrors (`0` bytes JMS proxy bandwidth) and local CUDA 13.0 layer reuse from `sql-netbench-base-gpu-netstack:arm64`.

All 5 images leave default `root` user and `WORKDIR /workspace` intact (required by Harbor 0.28.0 Codex `/tmp/codex-secrets/auth.json` injection) and pin `torch==2.14.1` (`+cu130`) via `PIP_CONSTRAINT=/etc/pip-constraints.txt` so downstream `pip install` calls never accidentally upgrade to `cu132` (`torch>=2.16`, incompatible with host Driver 580 / CUDA 13.0).

## Base Images Catalog

| Image | Size (Image ID) | Target EMBC Themes | Key Verified Pre-Installed Software | Matching Harbor Compose Template |
|---|---|---|---|---|
| `bmebench-base-common:arm64` | `1.81GB` (`4377d08cb3ad`) | Shared CPU/C++ foundation | Ubuntu 24.04 ARM64, Tsinghua TUNA APT (`ForceIPv4`, 15s timeout) & PyPI, `gcc 13.3.0`, `gfortran`, `cmake 3.28.3`, `ninja`, `ccache`, `libfftw3-dev`, `libeigen3-dev`, `libopenblas-dev`, `liblapack-dev`, `libhdf5-dev`, `libgl1`, `libglib2.0-0`, `numpy 2.5.5`, `scipy 1.18.1`, `pandas`, `scikit-learn`, `numba 0.68.1`, `h5py`, `matplotlib`, `networkx`, `pyyaml`, `tqdm`, `pytest`, `einops`, `statsmodels` | Plain Harbor container (CPU tasks) |
| `bmebench-base-imaging-gpu:arm64` | `9.17GB` (`1b4cb01d6ea5`) | `T02_BIIP_TECH`, `T03_MIC`, GPU `T08_BSWS`/`T10_TDST` | Inherits `common` + local CUDA `13.0.88` (`nvcc`/`ptxas`/`nvvm`/`NVRTC`/`cuBLAS`), **`torch 2.14.1+cu130`** (verified GB10 GPU matmul), `torchvision 0.29.2`, `torchaudio 2.11.1`, `triton 3.8.0`, `SimpleITK 2.6.0`, `nibabel 5.5.0`, `pydicom 3.0.2`, `scikit-image 0.26.0`, `opencv-python-headless 5.1.0.95`, `tifffile 2026.12.12`, `imageio 2.39.0`, `trimesh 5.2.6`, `timm 1.0.32`, `monai 1.6.2` | `compose-templates/docker-compose.gpu.yaml` |
| `bmebench-base-neuro-signal:arm64` | `9.40GB` (`8fa0b02daefc`, `+230MB` delta) | `T01_BSP`, `T07_NRE`, `T08_BSWS`, `T11_BHI` | Inherits `imaging-gpu` (CUDA 13.0 + PyTorch + OpenCV) + `mne 1.13.2`, `wfdb 7.1.0`, `PyWavelets 1.10.0` (`pywt`), `neurokit2 0.3.0`, `antropy 0.2.3`, `spikeinterface 0.106.2`, `brian2 2.10.1`, `lightgbm 4.7.0`, `xgboost 3.5.0` | `compose-templates/docker-compose.gpu.yaml` (or plain CPU) |
| `bmebench-base-physics-robotics:arm64` | `10.9GB` (`126462de1253`, `+1.73GB` delta) | `T06_CPS`, `T09_BRB`, `T10_TDST` | Inherits `imaging-gpu` + APT `libsuitesparse-dev`, `libgsl-dev`, `libboost-all-dev 1.83`, `libosmesa6-dev`, `libglfw3-dev`, `libsundials-dev 6.4.1`, `libpetsc-real-dev 3.19.6` + Python `casadi 3.8.2`, `cvxpy 1.10.0`, `osqp 1.1.3`, `scs 3.4.0`, `meshio 5.3.5`, `trimesh 5.2.6`, `pyvista 0.49.3`, `vtk 9.7.3`, `mujoco 4.2.0` | `compose-templates/docker-compose.gpu.yaml` (or plain CPU) |
| `bmebench-base-compbio-gpu:arm64` | `9.45GB` (`64f9c68ca8c8`, `+280MB` delta) | `T05_CSB` | Inherits `imaging-gpu` + APT `samtools 1.19.2`, `bcftools 1.19`, `bedtools 2.31.1`, `tabix 1.19`, `zlib1g-dev`, `libbz2-dev`, `liblzma-dev`, `r-base-core 4.3.3` + Python `biopython 1.89`, `pysam 0.24.1`, `anndata 0.13.5`, `scanpy 1.12.6`, `rdkit 2026.9.3`, `igraph 1.0.0`, `leidenalg 0.12.0` | `compose-templates/docker-compose.gpu.yaml` (or plain CPU) |

## Smoke-Test Verification Summary (All 5 Passed)
- **`bmebench-base-common:arm64`**: `user=root`, `pwd=/workspace`, `arch=aarch64`, `gcc 13.3.0`, `cmake 3.28.3`, `numpy 2.5.5`, `scipy 1.18.1`, `numba 0.68.1`, `pandas`, `scikit-learn`, `h5py`, `matplotlib`, `networkx`, `pyyaml`, `tqdm`, `pytest`, `einops`, `statsmodels`.
- **`bmebench-base-imaging-gpu:arm64`** (`--gpus all`): `nvcc 13.0.88`, `torch 2.14.1+cu130` (`torch.cuda.is_available() == True` on `NVIDIA GB10`, 512×512 GPU matmul passed), `SimpleITK`, `nibabel`, `pydicom`, `cv2`, `skimage`, `tifffile`, `imageio`, `trimesh`, `timm`, `monai`.
- **`bmebench-base-neuro-signal:arm64`** (`--gpus all`): `mne`, `wfdb`, `pywt`, `neurokit2`, `antropy`, `spikeinterface`, `brian2`, `lightgbm`, `xgboost`, `torch` (`cuda=True`).
- **`bmebench-base-physics-robotics:arm64`** (`--gpus all`): `casadi`, `cvxpy`, `osqp`, `scs`, `meshio`, `trimesh`, `pyvista`, `vtk`, `mujoco`, `torch` (`cuda=True`), plus all 7 APT physics/FEM C++ libraries.
- **`bmebench-base-compbio-gpu:arm64`** (`--gpus all`): `samtools`, `bcftools`, `bedtools`, `R 4.3.3`, `Bio`, `pysam`, `anndata`, `scanpy`, `rdkit`, `igraph`, `leidenalg`, `torch` (`cuda=True`, 256×256 GPU matmul passed).

## Usage in Harbor 0.28.0 BME-Bench Tasks
1. Set `FROM bmebench-base-<track>:arm64` in `tasks/<slug>/environment/Dockerfile`.
2. For GPU tasks, copy `/data/shared/benchmarks/bme-bench/base-images/compose-templates/docker-compose.gpu.yaml` to `tasks/<slug>/environment/docker-compose.yaml`.
3. Keep default `root` user and `WORKDIR /workspace` (do not add `USER` or `cap_drop`).
4. `PIP_INDEX_URL`, `PIP_BREAK_SYSTEM_PACKAGES=1`, `PIP_CONSTRAINT=/etc/pip-constraints.txt`, and `/etc/apt/apt.conf.d/99tuna-net` (`Acquire::ForceIPv4=true`) are already baked into the base images for fast domestic builds.
