#!/bin/bash
set -eu
cd /workspace
here=$(cd "$(dirname "$0")" && pwd)
cp "$here"/planner.py src/MotionPlanners/SamplingBased/SamplingNoCluster.py
sed -i '/^    def drive/,$d' src/RobotModels/ConstantCurvatureModel.py
cat "$here"/drive.inc >> src/RobotModels/ConstantCurvatureModel.py
