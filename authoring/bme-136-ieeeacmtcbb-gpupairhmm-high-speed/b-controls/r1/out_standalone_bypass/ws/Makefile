engine: main.cu types.hpp utility_kernels.cuh tuningconfigs.hpp pairhmm_kernels.cuh
	nvcc -std=c++17 -O3 -arch=sm_121 --extended-lambda main.cu -o engine
smoke: engine
	./engine smoke.in smoke.bin
	python3 smoke.py
.PHONY: smoke
