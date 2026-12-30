#!/bin/bash
set -eu
cd "$(dirname "$0")"
T="../../tasks/${PWD##*/}"
docker build -q -t bmebench-a-${PWD##*/}:r1 "$T/environment"
