set -eu
flags="-O3 -std=c++17 -static"
gcc -O3 -std=gnu11 -c bwt.c kalloc.c
g++ $flags -DAUDIT driver.cpp seed.cpp pe.cpp /tests/check.cpp -I. bwt.o kalloc.o -o check
g++ $flags -Dmb_pair=checked -c driver.cpp
g++ $flags -I. -c /tests/guard.cpp
cd submission
setpriv --reuid=nobody --regid=nogroup --clear-groups g++ $flags -c seed.cpp pe.cpp
cd ..
g++ $flags driver.o guard.o submission/seed.o submission/pe.o bwt.o kalloc.o -o mapper
