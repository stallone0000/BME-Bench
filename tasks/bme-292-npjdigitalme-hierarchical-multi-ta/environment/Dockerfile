FROM bmebench-base-neuro-signal:arm64
WORKDIR /workspace
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 TORCH_NUM_THREADS=2
COPY . /workspace/
RUN mkdir -p /opt/frozen && cp normalization.py losses.py /opt/frozen/ && chmod 700 /opt/frozen
