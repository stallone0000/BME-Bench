FROM bmebench-base-physics-robotics:arm64
WORKDIR /workspace
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
COPY . /workspace/
RUN mkdir -p cpp/build /opt/rig && g++ -O3 -std=c++17 -pthread -fPIC -shared -Icpp/include cpp/src/*.cpp -o cpp/build/libwbc.so && \
    cp -r wbc cpp coefficients.bin /opt/rig/ && python3 smoke.py
