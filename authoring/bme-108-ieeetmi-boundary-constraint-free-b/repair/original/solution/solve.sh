#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd /workspace
cp "$here"/{Model.h,ForceModel.cpp,ForceDrivenRegistration.cpp} src/
