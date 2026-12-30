#!/bin/bash
set -eu
sed -i '/^# Extension point/q' /workspace/trajectory.py
cat /solution/plan.py >> /workspace/trajectory.py
