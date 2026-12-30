from pathlib import Path
p=Path('tests/grader.cpp')
s=p.read_text().replace('vector<vector<Marks>> signal;', 'map<pair<int,int>,vector<Marks>> signal;')
s=s.replace('ct.signal.assign(P,{});','ct.signal.clear();').replace('vector<Probe> tag(P,Probe{-1,-1});','vector<vector<Probe>> tag(P);')
s=s.replace('int third=group[2].empty()?group[0][1]:group[2][0];','''bool duplex=group[1].size()>1 && !group[2].empty() && randi(rng,0,1);
        int third=(group[2].empty() || (!duplex && randi(rng,0,1))) ?group[0][1]:group[2][0];''')
s=s.replace('        shuffle(ids.begin(),ids.end(),rng);','''        for(int pass=0;pass<=int(duplex);pass++) {
        if(pass) ids={group[0][0],group[1][1],group[0][1]};
        shuffle(ids.begin(),ids.end(),rng);''')
s=s.replace('tag[path.id]=pool.probe[j];','''auto& site=pool.probe[j];
            if(!tag[path.id].empty() && tag[path.id][0].interval==site.interval && tag[path.id][0].pos==site.pos) {
                auto iv=g.intervals[site.interval];
                int a=iv.lo,b=iv.hi;
                if(g.edges[site.interval].is_centromeric) {
                    if(site.pos<CENT_STARTS[iv.chr]) b=CENT_STARTS[iv.chr]-1;
                    else a=CENT_ENDS[iv.chr]+1;
                }
                site.pos=site.pos==a?b:a;
            }
            tag[path.id].push_back(site);''').replace('        g.pools.push_back(pool);','        g.pools.push_back(pool);\n        }')
s=s.replace('ct.signal[pid].resize(n_states);','for(auto q:tag[pid]) ct.signal[{q.interval,q.pos}].resize(n_states);')
s=s.replace('auto probe=tag[pid];','for(auto probe:tag[pid])').replace('ct.signal[pid][s][t_idx]','ct.signal[{probe.interval,probe.pos}][s][t_idx]')
s=s.replace('ct.signal[pid][s]={','for(auto q:tag[pid]) ct.signal[{q.interval,q.pos}][s]={').replace('ct.signal[id][','ct.signal.at({probe.interval,probe.pos})[')
s=s.replace('d_sum += d * d;', 'd_sum += ldexp(d*d,-2*t-2);')
s=s.replace('0.61, 0.155,  0.80, 0.228,  0.57, 0.155,  2.70, 0.13','0.74, 0.192,  0.94, 0.266,  0.76, 0.218,  2.70, 0.17')
s=s.replace('0.50, 0.202,  2.10','0.64, 0.269,  2.10')
s=s.replace('reserve(4000)','reserve(9000)').replace('i < 4000;', 'i < 9000;').replace('calls\\": 4000','calls\\": 9000')
p.write_text(s)
p=Path('tests/test.sh')
s=p.read_text().replace('128 * 1024 * 1024  # 128','256 * 1024 * 1024  # 256').replace('4,000 calls','9,000 calls')
p.write_text(s)
p=Path('solution/model.inc')
s=p.read_text().replace('array<int,3> copies{};', 'map<pair<int,int>,array<int,3>> copies;')
s=s.replace('                    for(auto r:a) if','                    auto& at=s.copies[{i,x}];\n                    for(auto r:a) if').replace('s.copies[t]++','at[t]++')
s=s.replace('                s.copies={i,j,k};','''                for(auto& pool:g.pools) for(auto q:pool.probe)
                    if(g.bp[2*q.interval].path_ID==p.id) s.copies[{q.interval,q.pos}]={i,j,k};''')
s=s.replace('        auto [x,y,z]=pathID;', '''        vector<array<int,3>> mks[3];
        for(int j=0;j<3;j++) {
            auto q=pool.probe[j];
            for(auto& st:states[pathID[j]]) mks[j].push_back(st.copies.at({q.interval,q.pos}));
        }
        auto [x,y,z]=pathID;''')
for i,k in enumerate(['x','y','z']):s=s.replace('states['+k+']['+'abc'[i]+'].copies','mks['+str(i)+']['+'abc'[i]+']')
i=s.index('        for(auto& assay:assays) {')
j=s.index('        original.resize(P);',i)
s=s[:i]+'''        // Remove assignments inconsistent with a shared marker path or order.
        bool changed=true;
        while(changed) {
            changed=false;
            for(auto& assay:assays) {
                int orders=0;
                vector<vector<int>> keep(3);
                for(int i=0;i<3;i++) keep[i].assign(widths[assay.pathID[i]],-1);
                for(auto a:assay.allowed) if(mask>>a[3]&1) {
                    bool ok=true;
                    for(int i=0;i<3;i++){
                        auto& support=renumber[assay.pathID[i]];
                        if(!support.empty() && support[a[i]]<0) ok=false;
                    }
                    if(ok) {
                        orders|=1<<a[3];
                        for(int i=0;i<3;i++) keep[i][a[i]]=0;
                    }
                }
                if(mask!=orders) changed=true,mask=orders;
                for(int i=0;i<3;i++) {
                    auto& v=renumber[assay.pathID[i]];
                    if(v!=keep[i]) v.swap(keep[i]),changed=true;
                }
            }
        }
''' +s[j:]
s=s.replace('                int off=renumber','                if(renumber[x][a]<0 || renumber[y][b]<0 || renumber[z][c]<0) continue;\n                int off=renumber')
p.write_text(s)
