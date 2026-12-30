#!/bin/bash
set -eu
cd "$(dirname "$0")"
c=$PWD/a-controls/strong_competent_baseline
cd ../../tasks/${PWD##*/}
cp solution/solve.sh "$c"
sed -e '/for(int t=n-1;t>0;t--) suffix/c\    for(int t=0;t<n;t++){\n        Matrix h{};\n        for(int u=std::min(t+2,n-1);u>t;u--) h=backward(h,data[u],w[u]);\n        suffix[t]=h;\n    }' solution/kernel.cpp > "$c"/kernel.cpp
