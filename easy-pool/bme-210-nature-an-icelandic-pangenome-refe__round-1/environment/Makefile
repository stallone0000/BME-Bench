mapper: src/*.cpp src/*.hpp
	g++ -std=c++17 -O3 -DNDEBUG src/*.cpp -o mapper

smoke: mapper
	./mapper < smoke.txt | python3 smoke.py
