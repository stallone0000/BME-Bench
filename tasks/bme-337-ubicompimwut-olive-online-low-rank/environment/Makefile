CXXFLAGS = -O2 -std=c++17 -I/usr/include/eigen3
controller: run.cpp trainer.cpp *.hpp
	g++ $(CXXFLAGS) run.cpp trainer.cpp -o controller
smoke: controller
	python3 smoke.py
