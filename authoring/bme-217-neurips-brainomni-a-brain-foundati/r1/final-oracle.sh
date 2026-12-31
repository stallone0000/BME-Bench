#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
./verify.sh oracle final_dev
./verify.sh oracle final_fresh_repeat unseen
