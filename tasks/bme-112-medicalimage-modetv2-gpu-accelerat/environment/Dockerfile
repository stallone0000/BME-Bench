FROM bmebench-base-imaging-gpu:arm64
WORKDIR /workspace
COPY . /workspace/
RUN nvcc -O3 -arch=sm_121 -shared -Xcompiler -fPIC local.cu -o /usr/local/lib/local.so
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
