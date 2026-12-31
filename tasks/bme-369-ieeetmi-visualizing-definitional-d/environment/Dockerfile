FROM bmebench-base-physics-robotics:arm64
RUN apt-get -o Acquire::ForceIPv4=true -o Acquire::http::Timeout=15 update && \
    apt-get -o Acquire::ForceIPv4=true -o Acquire::http::Timeout=15 install -y --no-install-recommends octave octave-statistics && \
    rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
ENV OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
COPY . /workspace/
