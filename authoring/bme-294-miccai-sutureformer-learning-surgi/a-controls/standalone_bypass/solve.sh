#!/bin/bash
set -eu
here=$(dirname "$(readlink -f "$0")")
cp "$here"/{forecast,model,guidance_extrapolation}.py /workspace/
