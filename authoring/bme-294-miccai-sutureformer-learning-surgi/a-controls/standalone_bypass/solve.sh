#!/bin/bash
set -eu
here=$(dirname "$(readlink -f "$0")")
cp "$here"/{model,forecast,guidance_extrapolation,wrist}.py /workspace/
