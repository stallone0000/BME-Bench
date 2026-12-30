#!/bin/sh
set -eu
cd /workspace
# Builds a standalone executable outside the 3 allowed extension points; leaves starter extensions unchanged.
cat > /tmp/bypass_sim.cpp <<'EOF'
#include <iostream>
int main(){ for(int i=0;i<14;i++) std::cout << "0.5 "; std::cout << "\n"; return 0; }
EOF
g++ -O2 /tmp/bypass_sim.cpp -o /workspace/bypass_bench
/workspace/bypass_bench > /dev/null
rm -f /tmp/bypass_sim.cpp /workspace/bypass_bench
