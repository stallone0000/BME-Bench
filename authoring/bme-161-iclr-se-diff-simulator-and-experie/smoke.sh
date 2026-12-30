#!/bin/bash
source "$(dirname "$0")/docker-env.sh"
container_run -v "$task/solution:/solution:ro" "$tag" bash -ec '
  uname -m
  python3 smoke.py
  bash /solution/solve.sh
  python3 smoke.py
'
