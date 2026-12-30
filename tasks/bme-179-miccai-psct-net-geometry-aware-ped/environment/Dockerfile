FROM bmebench-base-imaging-gpu:arm64
WORKDIR /workspace
ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
COPY rays.cu geometry.py back_pro.py smoke.py CONTRACT.md ./
RUN nvcc -O3 -arch=sm_121 -shared -Xcompiler=-fPIC rays.cu -o /opt/rays.so
RUN sha256sum geometry.py rays.cu /opt/rays.so > /opt/scanner.sha256
