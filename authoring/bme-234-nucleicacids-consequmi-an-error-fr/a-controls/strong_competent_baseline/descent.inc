    // Exact steepest descent over parallel edges and all alternating
    // two-read exchanges in every tier, plus whole matching swaps.
    void descent(){
        while(true){
            double gain=-1e-9;
            int ba=0,bb=0,bm=0,bs[64],bt[64];
            auto test=[&](int a,int b,int m){
                double d=delta(a,b,0,m);
                if(d<gain){
                    gain=d;ba=a;bb=b;bm=m;
                    copy_n(src,m,bs);copy_n(dst,m,bt);
                }
            };
            for(int a=0;a<3;a++){
                for(int u=0;u<r;u++){
                    src[0]=pick[a][u];
                    for(int e:adj[u]){
                        int b=owner[e];
                        if(b<=a)continue;
                        dst[0]=e;
                        int v=inverse[a][tail(e)];
                        if(v==u)test(a,b,1);
                        if(v<=u)continue;
                        src[1]=pick[a][v];
                        for(int f:adj[v])if(owner[f]==b && tail(f)==tail(src[0])){
                            dst[1]=f;test(a,b,2);
                        }
                    }
                }
                for(int b=a+1;b<3;b++){
                    copy_n(pick[a],r,src);copy_n(pick[b],r,dst);
                    test(a,b,r);
                }
            }
            if(!bm)return;
            copy_n(bs,bm,src);copy_n(bt,bm,dst);
            accept(ba,bb,0,bm,gain);
        }
    }
