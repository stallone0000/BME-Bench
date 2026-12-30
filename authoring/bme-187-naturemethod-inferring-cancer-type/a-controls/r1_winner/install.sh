set -eu
cp "$(dirname "$0")"/*.{cpp,py} /workspace/
g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -shared -fPIC lineage_search.cpp -o lineage_search.so
