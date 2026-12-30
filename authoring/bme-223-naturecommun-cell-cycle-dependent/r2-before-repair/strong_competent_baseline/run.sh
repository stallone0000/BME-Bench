#!/bin/bash
set -eu
cd /controls/strong_competent_baseline
cat ../model.inc ve.inc update.inc > /workspace/genome.cpp
