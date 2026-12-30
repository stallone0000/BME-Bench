#!/bin/bash
set -eu
cp /controls/decoupled_or_static.py /workspace/sampling.py
sed -i "s/return loss_map.mean()/return loss_map/" /workspace/objective.py
