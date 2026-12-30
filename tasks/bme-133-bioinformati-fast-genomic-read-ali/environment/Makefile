CXXFLAGS=-O3 -std=c++17 -Wall -Wextra -Wno-sign-compare
CFLAGS=-O3 -std=gnu11 -Wall -Wextra -Wno-sign-compare
mapper: driver.o seed.o pe.o bwt.o kalloc.o
	$(CXX) $^ -o $@
driver.o seed.o pe.o: panel.hpp
seed.o bwt.o: bwt.h kommon.h kalloc.h
kalloc.o: kalloc.h
clean:
	rm -f mapper *.o
.PHONY: clean
