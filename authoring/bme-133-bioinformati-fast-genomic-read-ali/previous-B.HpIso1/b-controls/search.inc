#include <queue>
Extension mb_extend(const Library& l,const Read&r,const string&w){
    Extension result;
    set<string> paths;
    Model models[]={Model(r,w,l,0),Model(r,w,l,1)};
    for(int h=0;h<2;h++){
        auto& t=models[h];
        result.total[h]=t.total();
        int n=t.n,m=t.m;
        double best[153][145]{};
        auto edges=[&](int i,int j,auto use){
            use(i-1,j-1,1.);
            for(int k=1;k<=min(i-2,8+i-j);k++)use(i-k-1,j-1,t.ins[k]);
            for(int k=1;k<=min(j-2,8+j-i);k++)use(i-1,j-k-1,t.gap[k]);
        };
        best[0][0]=1;
        for(int i=1;i<=n;i++)for(int j=max(1,i-8);j<=min(m,i+8);j++)
            edges(i,j,[&](int x,int y,double g){
                best[i][j]=max(best[i][j],best[x][y]*g*t.emit[i][j]);
            });
        priority_queue<tuple<double,int,int,double,string>> q;
        q.emplace(best[n][m],-n,-m,1.,"");
        int count=0;
        while(!q.empty()&&count<24){
            auto [bound,a,b,v,s]=q.top();q.pop();
            int i=-a,j=-b;
            if(!i){paths.insert(s);++count;continue;}
            edges(i,j,[&](int x,int y,double g){
                double p=v*g*t.emit[i][j],u=p*best[x][y];
                if(u>=best[n][m]*1e-4&&u>0)
                    q.emplace(u,-x,-y,p,string(i-1-x,'I')+string(j-1-y,'D')+"M"+s);
            });
        }
    }
    for(auto& p:paths)result.rows.push_back({p,{double(models[0].weight(p)),double(models[1].weight(p))}});
    return result;
}
