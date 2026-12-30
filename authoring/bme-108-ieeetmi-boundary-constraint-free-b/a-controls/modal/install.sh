#!/bin/bash
set -eu
cp "$(dirname "$0")"/{Model.h,ForceModel.cpp,ForceDrivenRegistration.cpp} /workspace/src/
