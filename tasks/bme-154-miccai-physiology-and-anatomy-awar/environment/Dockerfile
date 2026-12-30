FROM bmebench-base-physics-robotics:arm64

WORKDIR /workspace

COPY CONTRACT.md /workspace/CONTRACT.md
COPY cli.py /workspace/cli.py
COPY check_smoke.py /workspace/check_smoke.py
COPY cardiac_dt /workspace/cardiac_dt
COPY smoke_data /workspace/smoke_data

RUN chmod +x /workspace/cli.py /workspace/check_smoke.py

ENV PYTHONPATH=/workspace
ENV OPENBLAS_NUM_THREADS=1
ENV OMP_NUM_THREADS=1
