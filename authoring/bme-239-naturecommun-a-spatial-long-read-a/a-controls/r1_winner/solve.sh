#!/bin/bash
set -eu
cd /workspace
cp /solution/{caller,umi_filtering}.py .
gcc -Wall -Wextra -O3 -fPIC -shared /solution/spatial_align.c -o spatial_align.so
