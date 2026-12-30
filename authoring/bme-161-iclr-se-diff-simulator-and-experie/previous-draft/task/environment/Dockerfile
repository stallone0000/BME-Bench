FROM bmebench-base-neuro-signal:arm64

WORKDIR /workspace

COPY . /workspace/

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/workspace
ENV OMP_NUM_THREADS=1
ENV MKL_NUM_THREADS=1
