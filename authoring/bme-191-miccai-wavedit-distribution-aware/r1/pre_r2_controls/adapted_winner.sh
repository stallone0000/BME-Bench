#!/bin/bash
set -eu
cp /controls/r0_winner/objective.py .
cp /controls/r0_winner/sampling.py original_sampler.py
cp /controls/adapted_winner.py sampling.py
