FROM bmebench-base-imaging-gpu:arm64

ENV DEBIAN_FRONTEND=noninteractive
ENV TORCH_CUDA_ARCH_LIST="12.0+PTX"
ENV PYTHONUNBUFFERED=1

RUN apt-get -o Acquire::ForceIPv4=true -o Acquire::http::Timeout=15 update && \
    apt-get install -y --no-install-recommends libglm-dev && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY workspace/submodules /workspace/submodules
RUN cd /workspace/submodules/simple-knn && python3 setup.py build_ext --inplace && \
    cd /workspace/submodules/depth-diff-gaussian-rasterization && python3 setup.py build_ext --inplace && \
    python3 -c 'import site, pathlib; p = pathlib.Path(site.getsitepackages()[0]) / "bmebench_submodules.pth"; p.write_text("/workspace\n/workspace/submodules/simple-knn\n/workspace/submodules/depth-diff-gaussian-rasterization\n")'

COPY workspace /workspace
COPY CONTRACT.md /workspace/CONTRACT.md

ENV PYTHONPATH=/workspace
