# syntax=docker/dockerfile:1
FROM bmebench-base-common:arm64

# Reuse native ARM64 CUDA 13.0 toolkit directly from local sql-netbench-base-gpu-netstack:arm64 (0 network bytes)
COPY --from=sql-netbench-base-gpu-netstack:arm64 /usr/local/cuda-13.0 /usr/local/cuda-13.0
RUN ln -sfn /usr/local/cuda-13.0 /usr/local/cuda \
    && ln -sfn targets/sbsa-linux/include /usr/local/cuda-13.0/include \
    && ln -sfn targets/sbsa-linux/lib /usr/local/cuda-13.0/lib64 \
    && printf "/usr/local/cuda-13.0/targets/sbsa-linux/lib\n" > /etc/ld.so.conf.d/cuda-13-0.conf \
    && ldconfig

ENV CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:${PATH} \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Pin torch==2.14.1 (cu130, matching host NVIDIA Driver 580 / CUDA 13.0 on GB10 sm_121)
# so downstream child images and pip installs never accidentally upgrade to cu132 (torch>=2.16).
RUN printf "torch==2.14.1\n" > /etc/pip-constraints.txt
ENV PIP_CONSTRAINT=/etc/pip-constraints.txt

# Install ARM64 CUDA 13.0 PyTorch stack from Tsinghua TUNA PyPI (domestic direct, 0 JMS)
RUN pip install --no-cache-dir \
    "torch==2.14.1" \
    torchvision \
    torchaudio

# Medical imaging & computer vision Python stack (resilient per-package fallback on ARM64)
RUN set -u; \
    PKGS="SimpleITK nibabel pydicom scikit-image opencv-python-headless tifffile imageio trimesh timm monai"; \
    if ! pip install --no-cache-dir $PKGS; then \
        for p in $PKGS; do \
            echo ">>> Installing $p"; \
            pip install --no-cache-dir "$p" || echo "WARN: skipped optional package $p"; \
        done; \
    fi; \
    pip list --format=freeze > /opt/bmebench-imaging-gpu-manifest.txt

WORKDIR /workspace
