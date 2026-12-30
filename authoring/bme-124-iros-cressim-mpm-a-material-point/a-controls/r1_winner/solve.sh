#!/bin/sh
set -eu
here=$(CDPATH= cd "$(dirname "$0")" && pwd)
cp "$here/core/constitutive_models.h" /workspace/core/constitutive_models.h
cp "$here/core/mpm_rigid_contact.h" /workspace/core/mpm_rigid_contact.h
cp "$here/identify.cpp" /workspace/identify.cpp
