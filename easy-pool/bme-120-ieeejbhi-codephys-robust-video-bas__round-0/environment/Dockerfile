FROM bmebench-base-neuro-signal:arm64
WORKDIR /workspace
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
COPY pulse.py spatial.py calibration.npy bench.py smoke.py CONTRACT.md ./
