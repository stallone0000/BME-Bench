# syntax=docker/dockerfile:1
FROM bmebench-base-imaging-gpu:arm64

# Computational & Systems Biology C/CLI + R foundation (Theme 5)
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        samtools \
        bcftools \
        bedtools \
        tabix \
        zlib1g-dev \
        libbz2-dev \
        liblzma-dev \
        r-base-core \
    && rm -rf /var/lib/apt/lists/*

# Upgrade Debian-managed packaging cleanly so anndata/scanpy resolve without RECORD errors,
# then install computational biology, genomics, single-cell & cheminformatics stack
RUN pip install --no-cache-dir --ignore-installed packaging \
    && set -u; \
    PKGS="biopython pysam anndata scanpy rdkit igraph leidenalg"; \
    if ! pip install --no-cache-dir $PKGS; then \
        for p in $PKGS; do \
            echo ">>> Installing $p"; \
            pip install --no-cache-dir "$p" || echo "WARN: skipped optional package $p"; \
        done; \
    fi; \
    pip list --format=freeze > /opt/bmebench-compbio-gpu-manifest.txt

WORKDIR /workspace
