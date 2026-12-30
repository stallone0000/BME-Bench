CC = g++
CFLAGS = -O3 -std=c++11 -Wall -MMD -MP

OBJS = Utils.o Utils2.o Utils3.o Utils4.o UtilsNumerical.o UnWeightedGraph.o \
       TreeBuilder.o RerootTreeUtils.o BioSequenceMatrix.o BinaryMatrix.o \
       GenotypeMatrix.o PhylogenyTreeBasic.o PhylogenyTree.o MarginalTree.o RBT.o \
       CltGenotype.o CltPerfPhyUtils.o CltDoublet.o CltErrRateInf.o \
       CltPerfPhyImp.o CltLocalSearch.o main.o

all: clt_engine

# Site reductions may reassociate in the neighborhood scan. Every accepted
# move and the final certificate are recomputed in double precision.
CltLocalSearch.o: CFLAGS += -fopenmp-simd -fno-signed-zeros -fno-trapping-math -fassociative-math

%.o: %.cpp
	$(CC) $(CFLAGS) -c $< -o $@

clt_engine: $(OBJS)
	$(CC) -o clt_engine $(OBJS) -lm -lpthread

clean:
	rm -f *.o *.d clt_engine

-include $(OBJS:.o=.d)
