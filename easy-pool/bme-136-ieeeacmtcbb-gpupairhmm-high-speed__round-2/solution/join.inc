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
