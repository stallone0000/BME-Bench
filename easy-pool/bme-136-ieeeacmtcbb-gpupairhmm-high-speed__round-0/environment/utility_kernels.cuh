// Modified extract: retain sequence conversion only. Apache-2.0.
#include <cuda/std/cstdint>

__global__
void convert_DNA(
    uint8_t * devChars,
    const int size) {

    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = blockDim.x * gridDim.x;

    for(int i = tid; i < size; i += stride){
        uint8_t AA = devChars[i];
        if (AA == 'A') AA = 0;
        else if (AA == 'C') AA = 1;
        else if (AA == 'G') AA = 2;
        else if (AA == 'T') AA = 3;
        else AA = 4;
        devChars[i] = AA;
    }
}
