#!/bin/bash
set -eu
cd /workspace
cp /solution/{caller,umi_filtering}.py .
gcc -O3 -Wall -Wextra -Werror -shared -fPIC /solution/tag_alignment.c -o tag_alignment.so -lm
