#!/bin/bash
set -eu
cd /workspace
here=$(dirname "$(realpath "$0")")
cp "$here"/{form_ed_ed_patches,EmbeddingsReduction}.py .
