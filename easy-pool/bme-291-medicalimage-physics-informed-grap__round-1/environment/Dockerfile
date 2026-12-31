FROM bmebench-base-physics-robotics:arm64
WORKDIR /workspace
ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
COPY main.py smoke.py CONTRACT.md ./
COPY transforms/ ./transforms/
