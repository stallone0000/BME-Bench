from pathlib import Path
p=Path('solution/model.inc')
s=p.read_text().replace('    vector<Signal> waves;', '    vector<Signal> waves;\n    array<int,3> copies{};')
s=s.replace('            Arm a=arm;', '''            Arm a=arm;
            vector<long long> scars;
            bool stable=false;''')
s=s.replace('                a=split(a,cut,bits&(4>>t));','''                if(!stable) {
                    auto L=lengthOf(a);
                    auto near=cut,dist=L/4+1;
                    for(auto j:scars) if(abs(j-cut)<dist || (abs(j-cut)==dist && j<near)) {
                        near=j;
                        dist=abs(j-cut);
                    }
                    if(dist<=L/4) stable=true,cut=near;
                    bool gain=bits&(4>>t);
                    vector<long long> next;
                    for(auto j:scars) {
                        if(gain || j<cut) next.push_back(j);
                        if(gain && j>cut) next.push_back(2*L-j);
                    }
                    if(gain && L>cut) next.push_back(L);
                    scars.swap(next);
                    a=split(a,cut,gain);
                }
                for(auto& pool:g.pools) for(auto [i,x]:pool.probe) {
                    auto iv=g.intervals[i];
                    if(g.bp[i*2].path_ID!=p.id) continue;
                    for(auto r:a) if(r.chr==iv.chr && r.hap==iv.hap &&
                        min(r.a,r.b)<=x && x<=max(r.a,r.b)) s.copies[t]++;
                }''')
s=s.replace('                add(s,0,arm,i-1);','                s.copies={i,j,k};\n                add(s,0,arm,i-1);')
s=s.replace('struct Problem {','''struct Inventory {
    array<int,3> pathID;
    vector<array<int,4>> allowed;
    Inventory(const Genome& g,const Pool& pool,const vector<vector<State>>& states) {
        for(int j=0;j<3;j++) pathID[j]=g.bp[2*pool.probe[j].interval].path_ID;
        auto [x,y,z]=pathID;
        for(int a=0;a<(int)states[x].size();a++)
        for(int b=0;b<(int)states[y].size();b++) {
            auto m=states[x][a].copies;
            for(int t=0;t<3;t++) m[t]+=states[y][b].copies[t];
            for(int c=0;c<(int)states[z].size();c++) {
                auto r=states[z][c].copies;
                if(m[0]+r[0]!=pool.early) continue;
                for(int h=0;h<2;h++)
                    if(m[1]+r[1]==2*pool.early-pool.slot[h] && m[2]+r[2]==pool.slot[1-h])
                        allowed.push_back({a,b,c,h});
            }
        }
    }
};
struct Problem {
    vector<vector<int>> original;
    vector<int> widths;
''')
s=s.replace('    Problem(const Genome& g) {','    Problem(const Genome& g,bool constrain=true) {')
i=s.index('        for(auto& p:g.paths)')
j=s.index('        int phase[',i)
s=s[:i]+'''        vector<Inventory> assays;
        for(auto& p:g.paths) {
            states.push_back(profile(g,p));
            widths.push_back(states.back().size());
        }
        vector<vector<int>> renumber(P);
        int mask=3;
        if(constrain) for(auto& pool:g.pools) {
            assays.emplace_back(g,pool,states);
            int valid=0;
            for(auto a:assays.back().allowed) valid|=1<<a[3];
            mask&=valid;
        }
        for(auto& assay:assays) {
            for(int v:assay.pathID) renumber[v].assign(widths[v],-1);
            for(auto a:assay.allowed) if(mask>>a[3]&1)
                for(int i=0;i<3;i++) renumber[assay.pathID[i]][a[i]]=0;
        }
        original.resize(P);
        for(int v=0;v<P;v++) {
            vector<State> reduced;
            Factor f{{v},{}};
            for(int j=0;j<widths[v];j++) {
                if(!renumber[v].empty()) {
                    if(renumber[v][j]<0) continue;
                    renumber[v][j]=reduced.size();
                }
                original[v].push_back(j);
                f.logw.push_back(states[v][j].logp);
                reduced.push_back(move(states[v][j]));
            }
            states[v].swap(reduced);
            dims[v]=states[v].size();
            factors.push_back(move(f));
        }
''' + s[j:]
s=s.replace('        map<vector<int>,int> cache;', '''        for(auto& assay:assays) {
            auto [x,y,z]=assay.pathID;
            Vec weights(2*dims[x]*dims[y]*dims[z],-INFINITY);
            for(auto [a,b,c,h]:assay.allowed) if(mask>>h&1) {
                int off=renumber[x][a]+dims[x]*(renumber[y][b]+dims[y]*(renumber[z][c]+dims[z]*h));
                weights[off]=0;
            }
            factors.push_back({{x,y,z,n-1},move(weights)});
        }
        map<vector<int>,int> cache;''')
p.write_text(s)
p=Path('solution/marginal.inc')
s=p.read_text().replace('            for(int j=0;j<d[x];j++) sum+=','''            if(!isfinite(peak)) {
                fill(a,a+d[x],0.);
                message.push_back(-INFINITY);
                continue;
            }
            for(int j=0;j<d[x];j++) sum+=''').replace('        if(x<n-1) out[x]=move(row);','''        if(x<(int)model.original.size()) {
            out[x].resize(model.widths[x]);
            for(int j=0;j<d[x];j++) out[x][model.original[x][j]]=row[j];
        } else if(x<n-1) out[x]=move(row);''')
p.write_text(s)
