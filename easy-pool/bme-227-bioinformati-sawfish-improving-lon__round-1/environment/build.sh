#!/bin/sh
set -eu
g++ -std=c++17 -O3 -I. src/alignment_engine.cpp src/sisd_alignment_engine.cpp src/graph.cpp main.cpp -o caller
