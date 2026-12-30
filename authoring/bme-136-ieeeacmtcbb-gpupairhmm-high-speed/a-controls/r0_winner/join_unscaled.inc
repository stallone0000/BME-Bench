__device__ Answer combine(const Boundary& l,const Boundary& r,int m,int n,int lane){
    double p=0,o=0,e=0,e2=0;
    auto merge=[&](Weight a,Weight b){
        p += a.p*b.p;
        o += a.o*b.p + a.p*b.o;
        e += a.e*b.p + a.p*b.e;
        e2 += a.e2*b.p + 2.0*a.e*b.e + a.p*b.e2;
    };
    for(int i=lane;i<m;i+=32){
        merge(l.m[i],r.m[i]);
        merge(l.i[i],r.i[i]);
        merge(l.d[i],r.d[i]);
    }
    auto plus=[] __device__ (double a,double b){ return a+b; };
    p = group_reduce_broadcast(0xffffffff,p,32,plus) + l.total.p + r.total.p;
    o = group_reduce_broadcast(0xffffffff,o,32,plus) + l.total.o + r.total.o;
    e = group_reduce_broadcast(0xffffffff,e,32,plus) + l.total.e + r.total.e;
    e2 = group_reduce_broadcast(0xffffffff,e2,32,plus) + l.total.e2 + r.total.e2;
    if(lane==0){
        double me=e/p;
        return {log10(p/n), o/p, me, fmax(0.0, e2/p - me*me)};
    }
    return {};
}
