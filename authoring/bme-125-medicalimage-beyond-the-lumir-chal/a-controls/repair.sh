#!/bin/bash
set -eu
cd /workspace
sed -i "s/align_corners=False/align_corners=True, padding_mode='border'/" geometry.py
