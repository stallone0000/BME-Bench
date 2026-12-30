    __device__ static Weight sum(Weight x,Weight y){return {x.p+y.p,x.count+y.count};}
    __device__ static Weight mul(Weight x,double y){return {x.p*y,x.count*y};}
    __device__ static Weight extend(Weight x,double y){return {x.p*y,(x.p+x.count)*y};}
    template<bool right>
    __device__ void relax(int base,int length,const Coefficients<numRegs>& q,const double* e,Border in){
        if(!right){
            if(!base)in.d={1,0};
            for(int k=0;k<4 && k+base<length;k++){
                Weight match=mul(sum(mul(in.c,q.alpha[k]),mul(in.d,q.beta[k])),e[k]);
                Weight vertical=sum(mul(in.a,q.delta[k]),extend(in.b,q.epsArray[k]));
                Weight horiz=sum(mul(M[k],q.sigma[k]),extend(D[k],q.epsArray[k]));
                in={match,vertical,M[k],sum(I[k],D[k])};
                M[k]=match;I[k]=vertical;D[k]=horiz;
                if(k+base+1==length)myResult=sum(myResult,sum(match,vertical));
            }
        }else{
            for(int k=3;k>=0;k--){
                if(base+k>=length)continue;
                bool terminal=base+k+1==length;
                Weight diag=mul(terminal?Weight{1,0}:sum(M[k],in.c),e[k]);
                Weight vert=terminal?Weight{1,0}:sum(I[k],in.d);
                Weight d=sum(in.b,extend(D[k],q.epsArray[k]));
                M[k]=sum(in.a,mul(D[k],q.sigma[k]));
                D[k]=d;I[k]=in.b;
                in={mul(diag,q.alpha[k]),mul(diag,q.beta[k]),mul(vert,q.delta[k]),extend(vert,q.epsArray[k])};
            }
            if(!base)myResult=sum(myResult,in.b);
        }
        send=in;
    }
