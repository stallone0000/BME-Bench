FROM bmebench-base-physics-robotics:arm64
WORKDIR /workspace
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
COPY *.py CONTRACT.md ./
RUN mkdir -p /opt/slice && cp mech_hyper.py td_mechHyp.py /opt/slice/
