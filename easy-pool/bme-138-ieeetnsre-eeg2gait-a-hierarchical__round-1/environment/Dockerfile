FROM bmebench-base-neuro-signal:arm64
WORKDIR /workspace
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
COPY graph.py trajectory.py smoke.py CONTRACT.md ./
