#!/bin/bash
set -eu
bash /solution/solve.sh
sed -i 's/opt(n,len(cdf),0,/opt(n,len(cdf),2,/' /workspace/decoder.py
