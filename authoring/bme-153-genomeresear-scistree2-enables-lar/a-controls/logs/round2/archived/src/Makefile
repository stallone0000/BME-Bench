CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
THREAD_FLAGS = -fopenmp

all: clt_engine

main.o Search.o: Search.hpp

%.o: %.cpp
	$(CXX) $(CXXFLAGS) $(THREAD_FLAGS) -c $< -o $@

clt_engine: main.o Search.o
	$(CXX) $(CXXFLAGS) $(THREAD_FLAGS) $^ -o $@

clean:
	rm -f *.o clt_engine

.PHONY: all clean
