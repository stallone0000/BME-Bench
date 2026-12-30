#!/bin/bash
set -eu
/solution/solve.sh
# Exact front end and diagnostic kernel, 96-start fully converged steepest
# single exchange on the joint variance-standardized objective.
sed -i 's/1.07,1.05,1.06,.86/1.,1.,1.,1./;s/300,80/0,96/' engine.py
