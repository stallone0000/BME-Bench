FROM bmebench-base-imaging-gpu:arm64
WORKDIR /workspace
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
COPY train_utils/ train_utils/
COPY weights.bin decode.py ./
RUN mkdir /opt/decoder && cp -r train_utils decode.py weights.bin /opt/decoder/
COPY smoke.py CONTRACT.md ./
