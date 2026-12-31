FROM bmebench-base-physics-robotics:arm64
ENV OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
WORKDIR /workspace
COPY . .
RUN g++ -std=c++17 -O2 -fPIC -shared native.cc -o /opt/sheet.so
RUN mkdir /opt/fixed && cp sheet.py transfer.cc batch.py /opt/fixed/
