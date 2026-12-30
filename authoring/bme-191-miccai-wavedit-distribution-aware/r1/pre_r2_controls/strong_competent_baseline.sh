#!/bin/bash
set -eu
cp /controls/strong_competent_baseline.py sampling.py
sed -i 's/return loss_map.mean()/return loss_map/' objective.py
