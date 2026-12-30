#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
./run.sh oracle timing_dev
./run.sh oracle timing_fresh "$(cat fresh-seed)"
./run.sh oracle timing_second "$(cat second-seed)"
