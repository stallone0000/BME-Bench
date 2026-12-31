#!/bin/sh
set -eu
sed -e 's/class Controller(ExoPolicy):/class Planner(ExoPolicy):/' \
    -e 's/0.20-velocity/0.40-velocity/g;s/0.20+velocity/0.40+velocity/g' \
    -e 's/target = np.clip(target, -0.81, 0.81)/target = self.demand * np.clip(target, -0.79, 0.79)/' \
    /controls/r0_winner/exo_policy.py > exo_policy.py
cat /controls/strong_competent_baseline.py >> exo_policy.py
