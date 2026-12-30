__device__ Answer combine(const Boundary& left,const Boundary& right,int m,int n,int lane){
    if(lane)return {};
    double z=left.total.p+right.total.p,t=left.total.count+right.total.count;
    auto path=[&](Weight l,Weight r){
        z+=l.p*r.p;t+=l.p*r.count+l.count*r.p;
    };
    for(int i=0;i<m;i++){
        path(left.m[i],right.m[i]);
        path(left.i[i],right.i[i]);
        path(left.d[i],right.d[i]);
    }
    return {log10(z/n),t/z};
}
