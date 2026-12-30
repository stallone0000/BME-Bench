FROM bmebench-base-compbio-gpu:arm64
RUN apt-get -o Acquire::ForceIPv4=true -o Acquire::http::Timeout=15 update && \
    apt-get install -y --no-install-recommends rustc && rm -rf /var/lib/apt/lists/*
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /workspace
COPY . /workspace/
RUN rustc --edition=2021 -O engine.rs -o /usr/local/bin/project
