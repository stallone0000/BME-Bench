FROM bmebench-base-compbio-gpu:arm64
WORKDIR /workspace
ENV OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
COPY . /workspace/
COPY network.py diffusion.py engine.py frozen.npz /opt/panel/
