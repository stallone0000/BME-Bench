FROM bmebench-base-neuro-signal:arm64

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    TORCH_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

WORKDIR /workspace

COPY CONTRACT.md /workspace/CONTRACT.md
COPY fedrad /workspace/fedrad
COPY smoke /workspace/smoke
