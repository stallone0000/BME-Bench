set -eu
for f in bwt kalloc; do gcc -O3 -std=gnu11 -c "$f.c"; done
g++ -O3 -std=c++17 -static -DAUDIT driver.cpp seed.cpp pe.cpp audit.cpp bwt.o kalloc.o -o audit
g++ -O3 -std=c++17 -c driver.cpp
for f in seed pe; do g++ -O3 -std=c++17 -static -I. -c "submission/$f.cpp" -o "$f.o"; done
g++ -static driver.o seed.o pe.o bwt.o kalloc.o -o mapper
