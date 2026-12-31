#!/bin/bash
set -eu
cd /workspace
sed -i '/^def restore(/,$d' ecg_data.py
sed -i '/^def encode(/,$d' ecg_loss.py
cat /solution/physical.py >> ecg_data.py
cat /solution/embedding.py >> ecg_loss.py
