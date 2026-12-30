__device__ Answer combine(const Boundary& l,const Boundary& r,int m,int n,int lane){
    Weight w{};
    auto merge=[&](Weight a,Weight b){
        w.p+=a.p*b.p;
        w.count+=a.p*b.count+a.count*b.p;
    };
    for(int i=lane;i<m;i+=32){
        merge(l.m[i],r.m[i]);
        merge(l.i[i],r.i[i]);
        merge(l.d[i],r.d[i]);
    }
    auto plus=[] __device__ (double a,double b){return a+b;};
    double p=group_reduce_broadcast(0xffffffff,w.p,32,plus)+l.total.p+r.total.p;
    double c=group_reduce_broadcast(0xffffffff,w.count,32,plus)+l.total.count+r.total.count;
    return {log10(p/n),c/p};
}
