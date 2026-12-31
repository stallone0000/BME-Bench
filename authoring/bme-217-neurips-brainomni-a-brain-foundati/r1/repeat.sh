#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
./verify.sh oracle final_fresh unseen
./verify.sh oracle final_dev_repeat
