set -eu
cd /workspace
cp /controls/r0_winner/{features.py,labels.py,depth_audit.py,depth_audit.cpp} .
g++ -std=c++17 -O3 -Wall -Wextra -Wpedantic -shared -fPIC depth_audit.cpp -o _depth_audit.so
