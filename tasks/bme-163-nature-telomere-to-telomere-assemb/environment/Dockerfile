FROM bmebench-base-compbio-gpu:arm64

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/workspace \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

RUN apt-get -o Acquire::ForceIPv4=true -o Acquire::http::Timeout=15 update && \
    apt-get install -y --no-install-recommends rustc cargo && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY engine /workspace/engine
RUN cargo build --manifest-path /workspace/engine/Cargo.toml --release --offline

COPY gpu_infer /workspace/gpu_infer
COPY smoke /workspace/smoke
COPY run_pipeline.py /workspace/run_pipeline.py
COPY CONTRACT.md /workspace/CONTRACT.md
RUN chmod +x /workspace/run_pipeline.py /workspace/smoke/check_smoke.py
