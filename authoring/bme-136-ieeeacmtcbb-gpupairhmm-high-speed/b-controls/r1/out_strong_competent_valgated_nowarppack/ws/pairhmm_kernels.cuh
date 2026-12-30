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
    Border previous;
    __device__ static Weight norm(Weight w){
        if(w.p==0.0) return {0.0,0.0,0.0,0.0,0,0};
        int s=0;
        double np=frexp(w.p,&s);
        double f=ldexp(1.0,-s);
        return {np,w.o*f,w.e*f,w.e2*f,w.exp+s,0};
    }
    __device__ static Weight add(Weight x,Weight y){
        if(x.p==0.0) return y;
        if(y.p==0.0) return x;
        if(x.exp<y.exp){ Weight t=x; x=y; y=t; }
        int diff=y.exp-x.exp;
        if(diff<-64) return x;
        double sy=ldexp(1.0,diff);
        return norm({x.p+y.p*sy, x.o+y.o*sy, x.e+y.e*sy, x.e2+y.e2*sy, x.exp, 0});
    }
    __device__ static Weight scale(double a,Weight x){
        if(a==0.0 || x.p==0.0) return {0.0,0.0,0.0,0.0,0,0};
        return norm({a*x.p, a*x.o, a*x.e, a*x.e2, x.exp, 0});
    }
    __device__ static Weight open_gap(double a,Weight x){
        if(a==0.0 || x.p==0.0) return {0.0,0.0,0.0,0.0,0,0};
        return norm({a*x.p, a*(x.o+x.p), a*x.e, a*x.e2, x.exp, 0});
    }
    __device__ static Weight extend_gap(double a,Weight x){
        if(a==0.0 || x.p==0.0) return {0.0,0.0,0.0,0.0,0,0};
        return norm({a*x.p, a*x.o, a*(x.e+x.p), a*(x.e2+2.0*x.e+x.p), x.exp, 0});
    }
    template<bool right>
    __device__ void relax(int base,int length,const Coefficients<numRegs>& q,
                          const double* emission,Border incoming){
        if constexpr(!right){
            Border diag=previous;
            previous=incoming;
            #pragma unroll
            for(int k=0;k<numRegs;k++){
                if(base+k<length){
                    if(base+k==0) diag.c={0.5,0.0,0.0,0.0,1,0}; // 1.0 = 0.5 * 2^1
                    Weight match=add(scale(q.alpha[k],diag.a),scale(q.beta[k],add(diag.b,diag.c)));
                    Weight ins=add(open_gap(q.delta[k],incoming.a),extend_gap(q.epsArray[k],incoming.b));
                    Weight del=add(open_gap(q.sigma[k],M[k]),extend_gap(q.epsArray[k],D[k]));
                    diag={M[k],I[k],D[k],{}};
                    M[k]=scale(emission[k],match);
                    D[k]=del;
                    I[k]=ins;
                    incoming={M[k],I[k],D[k],{}};
                    if(base+k==length-1) myResult=add(myResult,add(ins,M[k]));
                }
            }
            send=incoming;
        }else{
            #pragma unroll
            for(int k=numRegs-1;k>=0;k--){
                if(base+k<length){
                    Weight terminal=(base+k==length-1) ? Weight{0.5,0.0,0.0,0.0,1,0} : Weight{};
                    Weight u=scale(emission[k],add(terminal,add(M[k],incoming.c)));
                    Weight v=add(terminal,add(I[k],incoming.d));
                    M[k]=add(incoming.a,open_gap(q.sigma[k],D[k]));
                    I[k]=incoming.b;
                    D[k]=add(incoming.b,extend_gap(q.epsArray[k],D[k]));
                    incoming={scale(q.alpha[k],u),scale(q.beta[k],u),
                              open_gap(q.delta[k],v),extend_gap(q.epsArray[k],v)};
                }
            }
            send=incoming;
            if(base==0) myResult=add(myResult,incoming.b);
        }
    }
    // END EDIT
};

// BEGIN EDIT
__device__ Answer combine(const Boundary& l,const Boundary& r,int m,int n,int lane){
    auto norm=[](Weight w)->Weight{
        if(w.p==0.0) return {0.0,0.0,0.0,0.0,0,0};
        int s=0;
        double np=frexp(w.p,&s);
        double f=ldexp(1.0,-s);
        return {np,w.o*f,w.e*f,w.e2*f,w.exp+s,0};
    };
    auto addw=[&](Weight x,Weight y)->Weight{
        if(x.p==0.0) return y;
        if(y.p==0.0) return x;
        if(x.exp<y.exp){ Weight t=x; x=y; y=t; }
        int diff=y.exp-x.exp;
        if(diff<-64) return x;
        double sy=ldexp(1.0,diff);
        return norm({x.p+y.p*sy,x.o+y.o*sy,x.e+y.e*sy,x.e2+y.e2*sy,x.exp,0});
    };
    auto mulw=[&](Weight a,Weight b)->Weight{
        if(a.p==0.0 || b.p==0.0) return {0.0,0.0,0.0,0.0,0,0};
        a=norm(a); b=norm(b);
        return norm({
            a.p*b.p,
            a.o*b.p + a.p*b.o,
            a.e*b.p + a.p*b.e,
            a.e2*b.p + 2.0*a.e*b.e + a.p*b.e2,
            a.exp+b.exp, 0
        });
    };
    Weight w{};
    for(int i=lane;i<m;i+=32){
        w=addw(w,mulw(l.m[i],r.m[i]));
        w=addw(w,mulw(l.i[i],r.i[i]));
        w=addw(w,mulw(l.d[i],r.d[i]));
    }
    if(lane==0){
        w=addw(w,norm(l.total));
        w=addw(w,norm(r.total));
    }
    auto maxop=[] __device__ (int a,int b){ return a>b ? a : b; };
    auto plusop=[] __device__ (double a,double b){ return a+b; };
    int my_exp=(w.p>0.0) ? w.exp : -1000000000;
    int max_exp=group_reduce_broadcast(0xffffffff,my_exp,32,maxop);
    double sc=(w.p>0.0 && w.exp-max_exp>=-64) ? ldexp(1.0,w.exp-max_exp) : 0.0;
    double p=group_reduce_broadcast(0xffffffff,w.p*sc,32,plusop);
    double o=group_reduce_broadcast(0xffffffff,w.o*sc,32,plusop);
    double e=group_reduce_broadcast(0xffffffff,w.e*sc,32,plusop);
    double e2=group_reduce_broadcast(0xffffffff,w.e2*sc,32,plusop);
    if(lane==0){
        double lp=log10(p) + double(max_exp)*0.30102999566398119521 - log10(double(n));
        double mo=o/p;
        double me=e/p;
        double ve=fmax(0.0, e2/p - me*me);
        return {lp,mo,me,ve};
    }
    return {};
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
