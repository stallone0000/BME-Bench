#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
bash run2.sh oracle dev1
bash run2.sh oracle dev2
