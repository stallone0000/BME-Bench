FROM bmebench-base-physics-robotics:arm64
WORKDIR /workspace
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY . /workspace/
RUN make -j1 FEM3DD.o Projection.o Engine.o
