CXXFLAGS = -std=c++20 -O3 -ffp-contract=off -Wall -Wextra
SOURCES = driver.cpp core/pop_model.cpp core/generic_tree_prober.cpp core/ancestral_tree_prober.cpp core/coalescent.cpp core/panel.cpp
panel: $(SOURCES) $(wildcard core/*.h)
	$(CXX) $(CXXFLAGS) $(SOURCES) -o $@

.PHONY: smoke
smoke: panel
	./panel < tiny.in | python3 -c 'import sys,math; a=[r.split() for r in sys.stdin]; assert len(a)==6 and len(a[5])==7 and all(map(math.isfinite,map(float,a[5]))) and all(len(r)==13 and all(map(math.isfinite,map(float,r))) for r in a[:4]) and sorted(map(int,a[4]))==list(range(4)); print("interface OK")'
