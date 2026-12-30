#!/bin/bash
set -eu
cd "$(dirname "$0")"
cp acquisition.py ecg_mesh_model.py ventricular_filter.py /workspace/
