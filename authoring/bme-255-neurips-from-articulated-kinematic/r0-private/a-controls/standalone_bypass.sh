#!/bin/bash
# Install the working estimator only as an external entry point.
sed '/^# === TRACKING EXTENSION ===/q' action_utils.py > standalone.py
cat /solution/tracker.py >> standalone.py
sed 's/from action_utils/from standalone/' smoke.py | python3
