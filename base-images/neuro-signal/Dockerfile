# syntax=docker/dockerfile:1
FROM bmebench-base-imaging-gpu:arm64

# Neuro / Biosignal / Wearable / Clinical Informatics Python stack (Themes 1, 7, 8, 11)
# Inherits CUDA 13.0 + torch==2.14.1+cu130 + OpenCV/imaging layers with minimal delta.
RUN set -u; \
    PKGS="mne wfdb PyWavelets neurokit2 antropy spikeinterface brian2 lightgbm xgboost"; \
    if ! pip install --no-cache-dir $PKGS; then \
        for p in $PKGS; do \
            echo ">>> Installing $p"; \
            pip install --no-cache-dir "$p" || echo "WARN: skipped optional package $p"; \
        done; \
    fi; \
    pip list --format=freeze > /opt/bmebench-neuro-signal-manifest.txt

WORKDIR /workspace
