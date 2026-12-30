#!/bin/bash
set -eu
cd /workspace
cat /solution/model.inc /solution/marginal.inc > genome.cpp
