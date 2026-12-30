// Modified extract: multi-tile two-sided fragments, extended-exponent paired moments. Apache-2.0.
__constant__ double cPH2PR[128];
template<class T, class Op>
__device__
T group_reduce_broadcast(unsigned int groupmask, T value, int groupsize, Op op){
    for (int i=1; i<groupsize; i*=2){
        value = op(value, __shfl_xor_sync(groupmask, value, i, groupsize));
    }
    return value;
}

template<int numGroupsPerBlock, int group_size, int numRegs>
struct LambdaArray{
    static constexpr int rowsize = numGroupsPerBlock * group_size * numRegs;
    alignas(32) double data[5][rowsize];

    __host__ __device__
    double* operator[](int r){ return &data[r][0]; }
    __host__ __device__
    const double* operator[](int r) const { return &data[r][0]; }
};

template<int numRegs>
struct Coefficients{
    double beta[numRegs], alpha[numRegs], delta[numRegs], sigma[numRegs], epsArray[numRegs];
};

struct Border { Weight a,b,c,d; };
__device__ Weight adjacent(Weight v, int from){
    return {
        __shfl_sync(0xffffffff,v.p,from),
        __shfl_sync(0xffffffff,v.o,from),
        __shfl_sync(0xffffffff,v.e,from),
        __shfl_sync(0xffffffff,v.e2,from),
        __shfl_sync(0xffffffff,v.exp,from),
        0
    };
}
template<int numRegs>
struct State {
    Weight M[numRegs], I[numRegs], D[numRegs], myResult;
    Border send;
    // BEGIN EDIT
    Weight diagonalM, diagonalI, diagonalD;

    __device__ static Weight unit() {
        return {1.0, 0.0, 0.0, 0.0, 0, 0};
    }

    __device__ static Weight scale(Weight w, double factor) {
        return {w.p * factor, w.o * factor, w.e * factor, w.e2 * factor, w.exp, 0};
    }

    // Leave headroom for several unnormalized transitions before rescaling.
    __device__ static Weight normalize(Weight w) {
        if (w.p > 0.0 && w.p < 0x1p-32) {
            w = scale(w, 0x1p64);
            w.exp -= 64;
        } else if (w.p >= 0x1p32) {
            w = scale(w, 0x1p-64);
            w.exp += 64;
        }
        return w;
    }

    __device__ static Weight add(Weight a, Weight b) {
        if (a.p == 0.0) return b;
        if (b.p == 0.0) return a;
        if (a.exp < b.exp) {
            Weight previous = a;
            a = b;
            b = previous;
        }
        const int shift = b.exp - a.exp;
        // Even the squared-count contribution at this distance is negligible.
        if (shift < -960) return a;
        const double factor = __longlong_as_double(static_cast<long long>(1023 + shift) << 52);
        return {fma(b.p, factor, a.p), fma(b.o, factor, a.o),
                fma(b.e, factor, a.e), fma(b.e2, factor, a.e2), a.exp, 0};
    }

    __device__ static Weight opening(Weight w, double probability) {
        w.o += w.p;
        return scale(w, probability);
    }

    __device__ static Weight extension(Weight w, double probability) {
        w.e2 += 2.0 * w.e + w.p;
        w.e += w.p;
        return scale(w, probability);
    }

    template<bool right>
    __device__ void relax(int base, int length, const Coefficients<numRegs>& coeffs,
                          const double* emission, Border incoming) {
        if constexpr (!right) {
            // Insertions use this column, and diagonal moves use the saved prior column.
            Weight aboveM = incoming.a, aboveI = incoming.b;
            Weight oldAboveM = diagonalM, oldAboveI = diagonalI, oldAboveD = diagonalD;
            diagonalM = incoming.a;
            diagonalI = incoming.b;
            diagonalD = incoming.c;
            #pragma unroll
            for (int k = 0; k < numRegs; ++k) {
                const int row = base + k + 1;
                if (row <= length) {
                    Weight oldM = M[k], oldI = I[k], oldD = D[k];
                    Weight enterM = row == 1 ? scale(unit(), coeffs.beta[k]) :
                        add(scale(oldAboveM, coeffs.alpha[k]),
                            scale(add(oldAboveI, oldAboveD), coeffs.beta[k]));
                    M[k] = normalize(scale(enterM, emission[k]));
                    I[k] = normalize(add(opening(aboveM, coeffs.delta[k]),
                                         extension(aboveI, coeffs.epsArray[k])));
                    D[k] = normalize(add(opening(oldM, coeffs.sigma[k]),
                                         extension(oldD, coeffs.epsArray[k])));
                    if (row == length) myResult = normalize(add(myResult, add(M[k], I[k])));
                    aboveM = M[k];
                    aboveI = I[k];
                    oldAboveM = oldM;
                    oldAboveI = oldI;
                    oldAboveD = oldD;
                }
            }
            if (base + numRegs <= length) send = {M[numRegs-1], I[numRegs-1], D[numRegs-1], {}};
        } else {
            // Incoming terms already include the transition at the next read row.
            Border next = incoming;
            #pragma unroll
            for (int k = numRegs - 1; k >= 0; --k) {
                const int row = base + k + 1;
                if (row <= length) {
                    // Complete suffixes allow a stop or an insertion at this column.
                    const Weight stop = row == length ? unit() : Weight{};
                    const Weight fullM = add(add(M[k], next.c), stop);
                    const Weight fullI = add(add(I[k], next.d), stop);
                    const Weight fullD = D[k];
                    // Crossing to this column from its left edge consumes a letter first.
                    M[k] = normalize(add(next.a, opening(fullD, coeffs.sigma[k])));
                    I[k] = normalize(next.b);
                    D[k] = normalize(add(next.b, extension(fullD, coeffs.epsArray[k])));

                    const Weight emitted = scale(fullM, emission[k]);
                    next = {normalize(scale(emitted, coeffs.alpha[k])),
                            normalize(scale(emitted, coeffs.beta[k])),
                            normalize(opening(fullI, coeffs.delta[k])),
                            normalize(extension(fullI, coeffs.epsArray[k]))};
                    if (row == 1) myResult = normalize(add(myResult, next.b));
                }
            }
            send = next;
        }
    }
    // END EDIT
};

// BEGIN EDIT
__device__ Answer combine(const Boundary& left,const Boundary& right,int m,int n,int lane){
    using Math = State<4>;
    Weight sum{};
    for (int i = lane; i < m; i += 32) {
        const Weight a[] = {left.m[i], left.i[i], left.d[i]};
        const Weight b[] = {right.m[i], right.i[i], right.d[i]};
        #pragma unroll
        for (int state = 0; state < 3; ++state) {
            const Weight x = a[state], y = b[state];
            if (x.p > 0.0 && y.p > 0.0) {
                const Weight product = {
                    x.p * y.p,
                    x.o * y.p + x.p * y.o,
                    x.e * y.p + x.p * y.e,
                    x.e2 * y.p + 2.0 * x.e * y.e + x.p * y.e2,
                    x.exp + y.exp, 0
                };
                sum = Math::normalize(Math::add(sum, Math::normalize(product)));
            }
        }
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        const Weight other = adjacent(sum, (lane + offset) % 32);
        if (lane < offset) sum = Math::normalize(Math::add(sum, other));
    }
    if (lane != 0) return {};
    sum = Math::normalize(Math::add(sum, Math::add(left.total, right.total)));
    const double mean = sum.e / sum.p;
    return {log10(sum.p / n) + sum.exp * 0.30102999566398119521,
            sum.o / sum.p, mean, fmax(0.0, fma(-mean, mean, sum.e2 / sum.p))};
}
// END EDIT

template<bool right, int group_size, int numRegs>
__global__ void align_partition(const Read* reads,const Fragment* parts,Boundary* output,
                                Border* seam,const int* order,int count){
    static_assert(group_size==32 && numRegs==4);
    constexpr int warpsize=32;
    constexpr int tileSize=group_size*numRegs;
    const int warp=threadIdx.x/32, slot=blockIdx.x*4+warp;
    if(slot>=count) return;
    const int id=order[slot];
    const int threadIdInGroup=threadIdx.x%32, threadGroupIdInWarp=0;
    const unsigned myGroupMask=0xffffffff;
    const Read& read=reads[blockIdx.y];
    const Fragment& part=parts[id];
    const int readLength=read.m, byteOffsetForRead=0;
    const uint8_t *base_quals=read.q, *readData=read.seq;
    __shared__ LambdaArray<1,group_size,numRegs> table[4];
    auto& lambda_array_permuted=table[warp];
    auto construct_PSSM_warp_coalesced = [&](int tileNr){
        __syncwarp(myGroupMask);

        const int tileOffset = tileNr * group_size * numRegs;
        const int nextTileOffset = (tileNr+1) * group_size * numRegs;

        const char4* QualsAsChar4 = reinterpret_cast<const char4*>(&base_quals[byteOffsetForRead]);
        const char4* ReadsAsChar4 = reinterpret_cast<const char4*>(&readData[byteOffsetForRead]);
        for(int i = tileOffset + 4*threadIdInGroup; i < nextTileOffset; i += 4*group_size){
            alignas(32) double rowResult[5][4];
            #pragma unroll
            for(int j = 0; j < 5; j++){
                rowResult[j][0] = 0.0;
                rowResult[j][1] = 0.0;
                rowResult[j][2] = 0.0;
                rowResult[j][3] = 0.0;
            }
            if(i < min(readLength, nextTileOffset)){

                const char4 temp0 = QualsAsChar4[i/4];
                const char4 temp1 = ReadsAsChar4[i/4];
                alignas(4) char quals[4];
                memcpy(&quals[0], &temp0, sizeof(char4));
                alignas(4) char letters[4];
                memcpy(&letters[0], &temp1, sizeof(char4));

                double probs[4];
                #pragma unroll
                for(int c = 0; c < 4; c++){
                    probs[c] = cPH2PR[uint8_t(quals[c])];
                }

                #pragma unroll
                for(int c = 0; c < 4; c++){
                    rowResult[4][c] = 1.0 - probs[c]; //match

                    if(letters[c] < 4){
                        #pragma unroll
                        for (int j=0; j<4; j++){
                            rowResult[j][c] = (j == letters[c]) ? 1.0 - probs[c] : probs[c]/3.0; //match or mismatch
                        }
                    }else{
                        #pragma unroll
                        for (int j=0; j<4; j++){
                            rowResult[j][c] = 1.0 - probs[c]; //match
                        }
                    }
                }
            }

            constexpr int numAccesses = numRegs/4;

            const int accessChunkInTile = (i-tileOffset)/4;
            const int accessChunkIdInThread = accessChunkInTile % numAccesses;
            const int targetThreadIdInGroup = accessChunkInTile / numAccesses;
            const int targetThreadIdInWarp = threadGroupIdInWarp * group_size + targetThreadIdInGroup;

            const int outputAccessChunk = accessChunkIdInThread * warpsize + targetThreadIdInWarp;
            const int outputCol = outputAccessChunk;


            #pragma unroll
            for (int j=0; j<5; j++){
                double4_32a* rowPtr = (double4_32a*)(&lambda_array_permuted[j][0]);
                rowPtr[outputCol] = *((double4_32a*)&rowResult[j][0]);
            }
        }

        __syncwarp(myGroupMask);
    };

    const int lane=threadIdInGroup;
    const int numTiles=(readLength+tileSize-1)/tileSize;
    const int rank=right ? 31-lane : lane;
    const int from=right ? (lane+1)%32 : (lane+31)%32;
    Border* mySeam=seam ? (seam + (size_t(blockIdx.y)*count+id)*MAXH) : nullptr;
    Boundary& out=output[size_t(blockIdx.y)*count+id];

    for(int pass=0; pass<numTiles; ++pass){
        const int tileNr = right ? (numTiles - 1 - pass) : pass;
        construct_PSSM_warp_coalesced(tileNr);
        const int base = tileNr * tileSize + lane * numRegs;
        Coefficients<numRegs> coeffs{};
        #pragma unroll
        for(int k=0;k<numRegs;k++){
            int i=base+k;
            if(i<readLength){
                coeffs.delta[k]=cPH2PR[read.ins[i]];
                coeffs.sigma[k]=cPH2PR[read.del[i]];
                coeffs.alpha[k]=1.0-(coeffs.delta[k]+coeffs.sigma[k]);
                coeffs.epsArray[k]=cPH2PR[read.gap[i]];
                coeffs.beta[k]=1.0-coeffs.epsArray[k];
            }
        }
        State<numRegs> state{};
        int hap_letter=0;
        for(int t=0;t<part.n+31;t++){
            hap_letter=__shfl_sync(myGroupMask,hap_letter,from);
            if(rank==0 && t<part.n) hap_letter=part.seq[right ? part.n-1-t : t];
            Border b=state.send;
            Border in{adjacent(b.a,from),adjacent(b.b,from),adjacent(b.c,from),adjacent(b.d,from)};
            if(rank==0){
                in = (pass>0 && t<part.n) ? mySeam[t] : Border{};
            }
            if(t>=rank && t<rank+part.n){
                state.template relax<right>(base,readLength,coeffs,
                    &lambda_array_permuted[hap_letter][lane*numRegs],in);
            }
            if(rank==31 && pass+1<numTiles && t>=31 && t<31+part.n){
                mySeam[t-31]=state.send;
            }
        }
        __syncwarp(myGroupMask);
        #pragma unroll
        for(int i=0;i<numRegs;i++){
            out.m[base+i]=state.M[i];
            out.i[base+i]=state.I[i];
            out.d[base+i]=state.D[i];
        }
        if constexpr (!right){
            if(tileNr==numTiles-1 && lane==((readLength-1)%tileSize)/numRegs)
                out.total=state.myResult;
        }else{
            if(tileNr==0 && lane==0)
                out.total=state.myResult;
        }
    }
}

__global__ void join(const Read* reads, const Edge* edges,
                     const Boundary* cache, int cache_cap,
                     const Boundary* miss_left, int nl,
                     const Boundary* miss_right, int nr,
                     Answer* answers){
    Edge e=edges[blockIdx.x];
    int r=blockIdx.y;
    const Boundary& lb = e.left_cached  ? cache[size_t(r)*cache_cap + e.left]
                                        : miss_left[size_t(r)*nl + e.left];
    const Boundary& rb = e.right_cached ? cache[size_t(r)*cache_cap + e.right]
                                        : miss_right[size_t(r)*nr + e.right];
    Answer a=combine(lb,rb,reads[r].m,e.n,threadIdx.x);
    if(threadIdx.x==0) answers[size_t(r)*gridDim.x+blockIdx.x]=a;
}
