FROM bmebench-base-neuro-signal:arm64
WORKDIR /workspace
ENV OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
COPY . /workspace/
RUN mkdir -p /opt/reader && cp utils.py reader.py relation.py rewards.py /opt/reader/ && cp LICENSE /opt/reader/
