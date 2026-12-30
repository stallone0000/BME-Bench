# syntax=docker/dockerfile:1
FROM bmebench-base-imaging-gpu:arm64

# Physics, Cardiopulmonary, Biomechanics, Robotics & Therapy system libraries (Themes 6, 9, 10)
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libsuitesparse-dev \
        libgsl-dev \
        libboost-all-dev \
        libosmesa6-dev \
        libglfw3-dev \
    && (apt-get install -y --no-install-recommends libsundials-dev || echo "WARN: libsundials-dev unavailable") \
    && (apt-get install -y --no-install-recommends libpetsc-real-dev || echo "WARN: libpetsc-real-dev unavailable") \
    && rm -rf /var/lib/apt/lists/*

# Optimization, FEM mesh, 3D visualization & physics simulation Python stack (resilient per-package fallback on ARM64)
RUN set -u; \
    PKGS="casadi cvxpy osqp scs meshio trimesh pyvista vtk mujoco"; \
    if ! pip install --no-cache-dir $PKGS; then \
        for p in $PKGS; do \
            echo ">>> Installing $p"; \
            pip install --no-cache-dir "$p" || echo "WARN: skipped optional package $p"; \
        done; \
    fi; \
    pip list --format=freeze > /opt/bmebench-physics-robotics-manifest.txt

WORKDIR /workspace
