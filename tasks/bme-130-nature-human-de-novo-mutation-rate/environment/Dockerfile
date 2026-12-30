FROM bmebench-base-compbio-gpu:arm64
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /workspace
COPY LICENSE.md CONTRACT.md inheritance.py consistency.py panel.py smoke.py ./
