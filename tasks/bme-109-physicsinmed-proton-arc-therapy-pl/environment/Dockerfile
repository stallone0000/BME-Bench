FROM bmebench-base-physics-robotics:arm64
RUN printf "scikit-build-core==0.9.10\npybind11==2.13.6\n" > /tmp/build.txt && PIP_CONSTRAINT=/tmp/build.txt CMAKE_ARGS="-DBUILD_CLOUD_CLIENT=OFF -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF" CMAKE_BUILD_PARALLEL_LEVEL=2 python3 -m pip install --break-system-packages --no-cache-dir ruckig==0.12.2
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /workspace
COPY . /workspace/
