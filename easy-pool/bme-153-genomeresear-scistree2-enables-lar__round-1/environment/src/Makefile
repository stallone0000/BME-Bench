CC = g++
CFLAGS = -O3 -std=c++11 -Wall

OBJS = Utils.o Utils2.o Utils3.o Utils4.o UtilsNumerical.o UnWeightedGraph.o \
       TreeBuilder.o RerootTreeUtils.o BioSequenceMatrix.o BinaryMatrix.o \
       GenotypeMatrix.o PhylogenyTreeBasic.o PhylogenyTree.o MarginalTree.o RBT.o \
       CltGenotype.o CltPerfPhyUtils.o CltDoublet.o CltErrRateInf.o \
       CltPerfPhyImp.o CltLocalSearch.o main.o

all: clt_engine

%.o: %.cpp
	$(CC) $(CFLAGS) -c $< -o $@

clt_engine: $(OBJS)
	$(CC) -o clt_engine $(OBJS) -lm -lpthread

clean:
	rm -f *.o clt_engine
