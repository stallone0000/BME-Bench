    Border previous;
    __device__ static Weight add(Weight x,Weight y){
        return {x.p+y.p,x.count+y.count};
    }
    __device__ static Weight scale(double p,Weight x){
        return {p*x.p,p*x.count};
    }
    __device__ static Weight extend(double p,Weight x){
        return {p*x.p,p*(x.p+x.count)};
    }
    template<bool right>
    __device__ void relax(int base,int length,const Coefficients<numRegs>& q,
                          const double* emission,Border incoming){
        if constexpr(!right){
            // Previous column at preceding lane, plus the current column there.
            Border diag=previous;
            previous=incoming;
            #pragma unroll
            for(int k=0;k<numRegs;k++){
                if(base+k<length){
                    if(base+k==0) diag.c={1,0};
                    Weight match=add(scale(q.alpha[k],diag.a),scale(q.beta[k],add(diag.b,diag.c)));
                    Weight ins=add(scale(q.delta[k],incoming.a),extend(q.epsArray[k],incoming.b));
                    Weight del=add(scale(q.sigma[k],M[k]),extend(q.epsArray[k],D[k]));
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
            // Adjoint through insertion closure first, then through a column advance.
            #pragma unroll
            for(int k=numRegs-1;k>=0;k--){
                if(base+k<length){
                    Weight terminal={double(base+k==length-1),0};
                    Weight u=scale(emission[k],add(terminal,add(M[k],incoming.c)));
                    Weight v=add(terminal,add(I[k],incoming.d));
                    M[k]=add(incoming.a,scale(q.sigma[k],D[k]));
                    I[k]=incoming.b;
                    D[k]=add(incoming.b,extend(q.epsArray[k],D[k]));
                    incoming={scale(q.alpha[k],u),scale(q.beta[k],u),
                              scale(q.delta[k],v),extend(q.epsArray[k],v)};
                }
            }
            send=incoming;
            if(base==0) myResult=add(myResult,incoming.b);
        }
    }
