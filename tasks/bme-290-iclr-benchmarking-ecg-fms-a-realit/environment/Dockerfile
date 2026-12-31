FROM bmebench-base-neuro-signal:arm64
WORKDIR /workspace
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
COPY clinical_ts /workspace/clinical_ts
COPY CONTRACT.md smoke.py parameters.json probe.py pipeline.py /workspace/
