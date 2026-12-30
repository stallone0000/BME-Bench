from pathlib import Path
a=Path(__file__).resolve().parents[2]
n=a.name
t=a.parents[2]/'tasks'/n
old=a.parents[2]/'easy-pool'/(n+'__round-1')/'solution'
sh=(old/'solve.sh').read_text().replace('    w = np.column_stack', '''    checkpoint = (tail == 4) | (np.arange(n)%32 == 31)
    mode = ((np.cumsum(checkpoint) - checkpoint) % 2 == 1) | read
    tail += .5 * checkpoint
    w = np.column_stack''').replace('((tail == 4) | (np.arange(n)%32 == 31))])','checkpoint, mode])')
(t/'solution/solve.sh').write_text(sh)
s=(old/'kernel.cpp').read_text().replace('D=13, W=448','D=19, W=384').replace('read,tail,checkpoint;', 'read,tail,checkpoint,full;')
s=s[:s.index('// State layout')]+'''// Per pair: preview and full at [0,12), live at [12,18), downstream at 18.
Matrix backward(Matrix h, const Pair& p, Weight w) {
    Vec decay{}, merge{};
    decay.v[18]=rho;
    h.h[18][18]+=2.4+w.tail;
    for(int l=0;l<2;l++){
        Vec obs{};
        const Sample& s=p.s[l];
        for(int j=0;j<3;j++){
            int i=6*l+j, m=12+3*l+j;
            decay.v[i]=decay.v[i+3]=decay.v[m]=s.a[j];
            h.h[m][m]+=1.+w.tail;
            for(int k:{i,i+3}){
                h.h[k][k]+=.32+w.tail+w.checkpoint;
                h.h[m][m]+=w.checkpoint;
                h.h[k][m]-=w.checkpoint;
                h.h[m][k]-=w.checkpoint;
            }
            obs.v[m]=s.c[j];
            merge.v[m]=mix*s.c[j];
        }
        obs.v[18]=.65;
        if(w.read) h.add(w.read,obs);
    }
'''+s[s.index('    // Pull back'):]
s=s.replace('[12]','[18]').replace('            b.v[6*l+j+3]', '            if(!plane || w.full) b.v[12+3*l+j]=p.s[l].b[j];\n            b.v[6*l+j+3]')
s=s.replace('int used[2];','int used[2], first, second;').replace('Options(const Pair& p)','Options(const Pair& p,bool full)').replace('                    a.read+=s.c[j]*a.shift.v[i+3];','''                    a.shift.v[12+3*l+j]=a.shift.v[i+(full?3:0)];
                    a.read+=s.c[j]*a.shift.v[12+3*l+j];''').replace('Options opt(p);','Options opt(p,w[t].full);')
s=s.replace('                        r[l]+=p.s[l].c[j]*y.v[d+3];','''                        int m=12+3*l+j;
                        y.v[m]=prev.y.v[m]*p.s[l].a[j];
                        r[l]+=p.s[l].c[j]*y.v[m];''')
s=s.replace('double coarse=0, fine=0','double coarse=0, fine=0').replace('                        coarse+=u*u;','''                        double live=y.v[12+3*l+j]+s.v[12+3*l+j];
                        coarse+=u*u+v*v;''').replace('fine+=v*v;', 'fine+=live*live;').replace('gap+=square(u-v);','gap+=square(u-live)+square(v-live);').replace('std::abs(v)}','std::abs(v),std::abs(live)}').replace('(.46+w[t].tail)','(.32+w[t].tail)')
s=s.replace('                    double u=r[0]', '''                    // Store the token after each issue. Age eight releases a slot.
                    if((a==1)+(b==1)+(prev.first>t-7 && prev.first>0)+(prev.second>t-7 && prev.second>0)>2) continue;
                    double u=r[0]''').replace('                x.cost=c.cost;', '''                x.first=paths_dummy;
                x.cost=c.cost;''').replace('                x.first=paths_dummy;\n','').replace('                double r[2]{};', '''                next.first=prev.first;
                next.second=prev.second;
                double r[2]{};''').replace('                    x.used[l]+=(k==1);','''                    if(k==1){ x.first=x.second; x.second=t+1; x.used[l]++; }
                    for(int j=12+3*l;j<15+3*l;j++) x.y.v[j]+=o.shift.v[j];''')
s=s.replace('struct Point { double value, cost;', 'struct Point { double value, delta, cost;').replace('const Pair& query,int plane,int limit','const Pair& query,const Vec& old,int plane,int limit').replace('        double x=0;', '        double x=0,d=0;').replace('            x+=query.s[l]', '''        {
            int m=12+3*l+j;
            d+=query.s[l].b[j]*(b.paths[i].y.v[m]-.4*old.v[m]);
            x+=query.s[l]''').replace('        v.push_back({x/std::sqrt(12.),','        }\n        v.push_back({x/std::sqrt(12.),d/std::sqrt(12.),').replace('if(u.value==a.value)','if(u.value==a.value && u.delta==a.delta)').replace('a.value+b.value+c.value,a.cost','a.value+b.value+c.value,a.delta+b.delta+c.delta,a.cost')
s=s.replace('Point best{0.,1e100,0};','Point best{0.,0.,1e100,0};').replace('slots=16384','slots=32768').replace('std::sqrt(50./price)','std::sqrt(12./price)').replace('auto bin=[&](double x){return int(std::floor(x/width)) & (slots-1);};','''auto bucket=[](int x,int y){return (x*73856093u ^ y*19349663u) & (slots-1);};
        auto bin=[&](double x){return int(std::floor(x/width));};''').replace('int k=bin(right[i].value);','int k=bucket(bin(right[i].value),bin(right[i].delta));').replace('int k=bin(-a.value);','int k=bin(-a.value),h=bin(-a.delta);').replace('for(int d=-1;d<=1;d++){','for(int d=-1;d<=1;d++) for(int e=-1;e<=1;e++){').replace('head[(k+d)&(slots-1)]','head[bucket(k+d,h+e)]').replace('double score=a.cost+b.cost+price*x*x;', 'double y=a.delta+b.delta;\n                    double score=a.cost+b.cost+price*(x*x+y*y);').replace('best={x,score,a.index};','best={x,y,score,a.index};')
s=s.replace('    List lists[6];','    Vec cache[4][6]{};\n    List lists[6];').replace('4.e12,3.e12','4.e6,4.e6').replace('int q=stop-1+16;', 'int q=stop-1+16;\n            int slot=(stop/8)%4;').replace('data[p*n+q],3*full,','data[p*n+q],cache[slot][p],3*full,').replace('std::abs(best.value)>1.5e-6','std::hypot(best.value,best.delta)>.0013').replace('square(best.value)/1.e-13','(square(best.value)+square(best.delta))/2.e-7').replace('(full?3.e12:4.e12)','4.e6').replace('                    beam[p].commit(start,stop,choice[p],out+2*p*n);','''                {
                    beam[p].commit(start,stop,choice[p],out+2*p*n);
                    cache[slot][p]=beam[p].root.y;
                }''')
(t/'solution/kernel.cpp').write_text(s)
