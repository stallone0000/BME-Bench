FROM bmebench-base-compbio-gpu:arm64

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace \
    OPENBLAS_NUM_THREADS=2 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

WORKDIR /workspace

COPY src /workspace/src
COPY clt_infer /workspace/clt_infer
COPY smoke /workspace/smoke
COPY CONTRACT.md /workspace/CONTRACT.md

RUN make -C /workspace/src clean && make -C /workspace/src -j2 && chmod +x /workspace/smoke/check_smoke.py
