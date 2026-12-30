#!/bin/bash
set -eu
cp /controls/strong_competent_baseline.py /workspace/sampling.py
sed -i "s/return loss_map.mean()/return loss_map/" /workspace/objective.py
