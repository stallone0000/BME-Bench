// Modified extract: sequence conversion and persistent boundary cache compaction. Apache-2.0.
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

__global__
void copy_cache_boundaries(
    const Boundary* prev_cache,
    const Boundary* miss_left,
    const Boundary* miss_right,
    Boundary* next_cache,
    const CacheCopy* ops,
    int cache_cap,
    int nl,
    int nr) {

    const CacheCopy op = ops[blockIdx.x];
    const int r = blockIdx.y;
    const Boundary* src =
        (op.src_kind == 0) ? &prev_cache[size_t(r) * cache_cap + op.src_idx] :
        (op.src_kind == 1) ? &miss_left[size_t(r) * nl + op.src_idx] :
                             &miss_right[size_t(r) * nr + op.src_idx];
    Boundary* dst = &next_cache[size_t(r) * cache_cap + op.dst_idx];

    const uint64_t* s64 = reinterpret_cast<const uint64_t*>(src);
    uint64_t* d64 = reinterpret_cast<uint64_t*>(dst);
    constexpr int words = int(sizeof(Boundary) / sizeof(uint64_t));
    for (int i = threadIdx.x; i < words; i += blockDim.x) {
        d64[i] = s64[i];
    }
}
