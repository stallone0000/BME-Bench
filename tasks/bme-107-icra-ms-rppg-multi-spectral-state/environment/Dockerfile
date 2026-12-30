FROM bmebench-base-neuro-signal:arm64
WORKDIR /workspace
ENV PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
COPY LICENSE CONTRACT.md calibration.bin loader.py reader.py scan.py smoke.py /workspace/
