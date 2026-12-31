#!/bin/sh
set -eu
cp /controls/strong_competent_baseline.py /workspace/controller.py
sed -i '1i from exo_policy import *' /workspace/controller.py
