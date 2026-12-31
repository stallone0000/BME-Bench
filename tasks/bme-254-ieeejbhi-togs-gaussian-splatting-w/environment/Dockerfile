FROM bmebench-base-imaging-gpu:arm64
WORKDIR /workspace
ENV OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
COPY . /workspace/
RUN mkdir /opt/reference_api && cp -r scene utils gaussian_renderer driver.py /opt/reference_api/
