CXXFLAGS = -std=c++17 -O3 -DNDEBUG -DEIGEN_USE_BLAS -I/usr/include/eigen3
core = FEM3DD.o Projection.o Engine.o
edit = ForceModel.o ForceDrivenRegistration.o
register: $(core) $(edit)
	$(CXX) -static $^ -lblas -o $@
$(edit): src/Model.h
%.o: src/%.cpp src/Engine.h src/Common.h src/FEM3DD.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
clean:
	rm -f *.o register
