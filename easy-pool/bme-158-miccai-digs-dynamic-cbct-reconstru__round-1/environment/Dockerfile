FROM bmebench-base-imaging-gpu:arm64

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get -o Acquire::ForceIPv4=true -o Acquire::http::Timeout=15 update -qq && \
    apt-get install -y -qq --no-install-recommends libglm-dev && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY cuda_ext /workspace/cuda_ext
RUN TORCH_CUDA_ARCH_LIST="12.1" pip install --no-cache-dir --no-build-isolation --no-deps \
    /workspace/cuda_ext/xray_gaussian_rasterization_voxelization && \
    rm -rf /workspace/cuda_ext/xray_gaussian_rasterization_voxelization/build \
           /workspace/cuda_ext/xray_gaussian_rasterization_voxelization/*.egg-info

COPY cbct4d /workspace/cbct4d
COPY smoke_data /workspace/smoke_data
COPY scripts /workspace/scripts
COPY CONTRACT.md /workspace/CONTRACT.md
COPY README.md /workspace/README.md

ENV PYTHONPATH="/workspace"
ENV PYTHONUNBUFFERED=1
