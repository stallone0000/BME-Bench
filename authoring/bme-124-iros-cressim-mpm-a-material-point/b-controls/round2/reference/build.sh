#!/bin/sh
set -eu
g++ -static -std=c++17 -O3 -ffp-contract=off -fno-strict-aliasing -I/usr/include/eigen3 driver.cpp engine.cpp operators.cpp identify.cpp observer.cpp -o bench
