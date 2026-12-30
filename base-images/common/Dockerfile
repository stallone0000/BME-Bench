# syntax=docker/dockerfile:1
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=UTC \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
    PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_NO_CACHE_DIR=1

# Configure Tsinghua TUNA Ubuntu 24.04 ARM64 APT mirror (domestic direct, 0 JMS) + IPv4/timeout guard
RUN printf 'Acquire::ForceIPv4 "true";\nAcquire::http::Timeout "15";\nAcquire::https::Timeout "15";\nAcquire::Retries "3";\n' \
        > /etc/apt/apt.conf.d/99tuna-net \
    && sed -i 's|http://ports.ubuntu.com/ubuntu-ports/|http://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports/|g' /etc/apt/sources.list.d/ubuntu.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        wget \
        git \
        tmux \
        vim-tiny \
        less \
        jq \
        procps \
        psmisc \
        lsof \
        file \
        unzip \
        xz-utils \
        build-essential \
        cmake \
        ninja-build \
        pkg-config \
        ccache \
        gfortran \
        libfftw3-dev \
        libeigen3-dev \
        libopenblas-dev \
        liblapack-dev \
        libhdf5-dev \
        libgl1 \
        libglib2.0-0 \
        python3 \
        python3-dev \
        python3-pip \
        python3-venv \
        python3-pytest \
        python3-yaml \
    && rm -rf /var/lib/apt/lists/* \
    && sed -i 's|http://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports/|https://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports/|g' /etc/apt/sources.list.d/ubuntu.sources

# Core scientific Python stack (single resolution pass for clean NumPy/SciPy/Numba ABI compatibility)
RUN pip install --no-cache-dir \
    numpy \
    scipy \
    pandas \
    scikit-learn \
    numba \
    h5py \
    matplotlib \
    networkx \
    pyyaml \
    tqdm \
    pytest \
    einops \
    statsmodels

WORKDIR /workspace
