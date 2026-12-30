#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
bash run2.sh oracle fresh1 fresh
bash run2.sh oracle fresh2 fresh
