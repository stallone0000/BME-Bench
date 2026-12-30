FROM bmebench-base-imaging-gpu:arm64
WORKDIR /workspace
COPY . /workspace/
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
RUN python3 smoke.py && rm grid.so
