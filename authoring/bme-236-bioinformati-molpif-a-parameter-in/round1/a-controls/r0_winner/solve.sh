set -eu
cp /controls/r0_winner/core/models/* /workspace/core/models/
g++ -std=c++17 -O3 -DNDEBUG -Wall -Wextra -fPIC -shared core/models/ensemble.cpp -o core/models/_ensemble.so
