FROM bmebench-base-neuro-signal:arm64
WORKDIR /workspace
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
COPY network.py engine.py weights.bin LICENSE smoke.py CONTRACT.md /workspace/
