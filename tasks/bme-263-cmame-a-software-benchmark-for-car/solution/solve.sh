#!/bin/bash
set -eu
cd /workspace
d=$(dirname "$(realpath "$0")")
sed -i '/^    def response(/,$d' solid_material.py
cat "$d/material.inc" >>solid_material.py
sed -i '/^    def identify(/,$d' solid_kinematics_constitutive.py
cat "$d/inverse.inc" >>solid_kinematics_constitutive.py
