FROM bmebench-base-physics-robotics:arm64
WORKDIR /workspace
ENV OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
COPY LICENSE CONTRACT.md mechanics.py register_to_atlas.py registration_stats.py smoke.py ./
