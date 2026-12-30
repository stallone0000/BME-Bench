    __device__ static Weight add(Weight x, Weight y){
        return {x.p+y.p, x.count+y.count};
    }

    __device__ static Weight scale(Weight x, double factor){
        return {x.p*factor, x.count*factor};
    }

    __device__ static Weight extend(Weight x, double factor){
        return {x.p*factor, (x.count+x.p)*factor};
    }

    template<bool right>
    __device__ void relax(int base, int length, const Coefficients<numRegs>& coeffs,
                          const double* emission, Border incoming){
        if constexpr (!right){
            // Pass both the previous-column diagonal and the current column.
            Weight oldMatch=incoming.a, oldGap=incoming.b;
            Weight newMatch=incoming.c, newInsertion=incoming.d;
            #pragma unroll
            for(int k=0;k<numRegs;k++){
                const int i=base+k+1;
                if(i<=length){
                    Weight diagonal=add(scale(oldMatch,coeffs.alpha[k]),
                                        scale(oldGap,coeffs.beta[k]));
                    if(i==1) diagonal.p+=coeffs.beta[k];
                    Weight insertion=add(scale(newMatch,coeffs.delta[k]),
                                         extend(newInsertion,coeffs.epsArray[k]));
                    Weight deletion=add(scale(M[k],coeffs.sigma[k]),
                                        extend(D[k],coeffs.epsArray[k]));
                    oldMatch=M[k];
                    oldGap=add(I[k],D[k]);
                    newMatch=scale(diagonal,emission[k]);
                    newInsertion=insertion;
                    M[k]=newMatch;
                    I[k]=newInsertion;
                    D[k]=deletion;
                    if(i==length) myResult=add(myResult,add(newMatch,insertion));
                }
            }
            send={oldMatch,oldGap,newMatch,newInsertion};
        }else{
            // Close over insertions and stopping in the current column,
            // then prepend a column advance to obtain the next boundary.
            #pragma unroll
            for(int k=numRegs-1;k>=0;k--){
                const int i=base+k+1;
                if(i<=length){
                    Weight stop{};
                    if(i==length) stop.p=1.0;
                    Weight fullMatch=add(add(M[k],incoming.c),stop);
                    Weight fullInsertion=add(add(I[k],incoming.d),stop);
                    M[k]=add(incoming.a,scale(D[k],coeffs.sigma[k]));
                    I[k]=incoming.b;
                    D[k]=add(incoming.b,extend(D[k],coeffs.epsArray[k]));
                    Weight paired=scale(fullMatch,emission[k]);
                    incoming={scale(paired,coeffs.alpha[k]),scale(paired,coeffs.beta[k]),
                              scale(fullInsertion,coeffs.delta[k]),
                              extend(fullInsertion,coeffs.epsArray[k])};
                    if(i==1) myResult=add(myResult,incoming.b);
                }
            }
            send=incoming;
        }
    }
