FROM bmebench-base-imaging-gpu:arm64
WORKDIR /workspace
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
COPY component.py cine.py smoke.py cardiac.json CONTRACT.md LICENSE NOTICE /workspace/
