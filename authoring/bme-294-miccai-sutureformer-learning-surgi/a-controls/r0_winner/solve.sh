#!/bin/bash
set -eu
here=$(dirname "$(readlink -f "$0")")
cp "$here"/{needle_fit,model,guidance_extrapolation}.py /workspace/
