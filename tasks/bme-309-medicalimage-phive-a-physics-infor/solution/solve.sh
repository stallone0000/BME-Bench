#!/bin/bash
set -eu
src=$(dirname "$0")
cp "$src/fit.py" /workspace/Model.py
cp "$src/panel.py" /workspace/engine.py
