    Border previous;
    __device__ static Weight add(Weight x, Weight y){
        return {x.p+y.p, x.o+y.o, x.e+y.e, x.e2+y.e2, 0, 0};
    }
    __device__ static Weight scale(double a, Weight x){
        return {a*x.p, a*x.o, a*x.e, a*x.e2, 0, 0};
    }
    __device__ static Weight open_gap(double a, Weight x){
        return {a*x.p, a*(x.o+x.p), a*x.e, a*x.e2, 0, 0};
    }
    __device__ static Weight extend_gap(double a, Weight x){
        return {a*x.p, a*x.o, a*(x.e+x.p), a*(x.e2+2.0*x.e+x.p), 0, 0};
    }
    template<bool right>
    __device__ void relax(int base, int length, const Coefficients<numRegs>& q,
                          const double* emission, Border incoming){
        if constexpr (!right){
            Border diag = previous;
            previous = incoming;
            #pragma unroll
            for(int k=0;k<numRegs;k++){
                if(base+k<length){
                    if(base+k==0) diag.c={1.0,0.0,0.0,0.0,0,0};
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
                    Weight terminal=(base+k==length-1) ? Weight{1.0,0.0,0.0,0.0,0,0} : Weight{};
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
