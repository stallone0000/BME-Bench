#!/bin/bash
set -eu
gcc -O3 -std=gnu11 -c bwt.c kalloc.c
g++ -O3 -std=c++17 -static -c seed.cpp pe.cpp guard.cpp
g++ -O3 -std=c++17 -static -Dmb_pair=checked_pair -c driver.cpp
g++ -static driver.o guard.o seed.o pe.o bwt.o kalloc.o -o mapper
g++ -O3 -std=c++17 -static -DAUDIT driver.cpp clean_seed.cc clean_pe.cc audit.cpp bwt.o kalloc.o -o audit
