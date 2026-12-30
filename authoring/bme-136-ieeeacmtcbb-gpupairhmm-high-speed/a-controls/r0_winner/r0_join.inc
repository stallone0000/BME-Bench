    Weight total{};
    for(int i=lane;i<m;i+=32){
        const Weight prefix[]={left.m[i],left.i[i],left.d[i]};
        const Weight suffix[]={right.m[i],right.i[i],right.d[i]};
        #pragma unroll
        for(int k=0;k<3;k++){
            total.p+=prefix[k].p*suffix[k].p;
            total.count+=prefix[k].count*suffix[k].p+prefix[k].p*suffix[k].count;
        }
    }
    if(lane==0){
        total.p+=left.total.p+right.total.p;
        total.count+=left.total.count+right.total.count;
    }
    for(int offset=16;offset>0;offset/=2){
        total.p+=__shfl_down_sync(0xffffffff,total.p,offset);
        total.count+=__shfl_down_sync(0xffffffff,total.count,offset);
    }
    if(lane==0) return {log10(total.p/n),total.count/total.p};
    return {};