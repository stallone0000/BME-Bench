#!/bin/bash
set -eu
cd /workspace
cp "$(dirname "$(readlink -f "$0")")"/{model,guidance_extrapolation}.py .
