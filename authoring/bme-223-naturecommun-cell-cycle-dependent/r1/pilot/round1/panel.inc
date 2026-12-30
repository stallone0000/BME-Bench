        g.q2=rng.randint(18,74);
        g.q3=rng.randint(20,78);
        g.phase_switch=rng.urange(.18,.46);
        g.swap_prior=rng.urange(.32,.68);
        // Geometry first. No selection on hidden histories or observations.
        vector<vector<Span>> spans(P);
        vector<vector<History>> support(P);
        vector<vector<double>> priors(P);
        vector<set<int>> boundaries(C);
        vector<vector<pair<int,int>>> active(C);
        for(int pid=0;pid<P;pid++){
            auto& p=g.paths[pid];
            long long L=0;
            bool bridge=p.n_centromere;
            bool on=!bridge;
            for(int j=0;j<(int)p.nodes.size();j+=2){
                int id=p.nodes[j]/2,dir=iv_inc[id]?1:-1;
                auto iv=g.intervals[id];
                int c=chr_to_idx[iv.chr];
                if(!on && segs[id].has_cent){
                    on=true;
                    if(dir>0) iv.lo=g.chromosomes[c].last+1;
                    else iv.hi=g.chromosomes[c].first-1;
                }
                if(!on || iv.lo>iv.hi) continue;
                spans[pid].push_back({id,dir>0?iv.lo:iv.hi,dir,L});
                L+=iv.hi-iv.lo+1;
                boundaries[c].insert(iv.lo);
                boundaries[c].insert(iv.hi+1);
                active[c].emplace_back(iv.lo,iv.hi);
            }
            if(bridge){
                for(int i:path_sites[pid]){
                    auto s=g.sites[i];
                    long long cut=-1;
                    for(auto& z:spans[pid]) if(z.iv==s.interval)
                        cut=z.offset+(z.dir>0?s.after-z.start+1:z.start-s.after);
                    assert(0<=cut && cut<L);
                    boundaries[chr_to_idx[g.intervals[s.interval].chr]].insert(s.after+1);
                    for(int a=0;a<=1;a++) for(int b=0;b<=1;b++) for(int f=0;f<=1;f++){
                        History h;
                        h.len[0]=L;
                        h.len[1]=a?2*L-cut:cut;
                        auto k=h.len[1]*g.q2/100;
                        h.len[2]=b?2*h.len[1]-k:k;
                        k=h.len[2]*g.q3/100;
                        h.len[3]=f?2*h.len[2]-k:k;
                        support[pid].push_back(h);
                        priors[pid].push_back(s.weight);
                    }
                }
            }else{
                int unit=p.is_circle?1:2;
                // Unlabelled replication products. Sum the mass of all allocations.
                function<void(History,int,int,double)> branch=[&](History h,int t,int n,double mass){
                    if(t==3){
                        support[pid].push_back(h);
                        priors[pid].push_back(mass);
                        return;
                    }
                    int choose=1;
                    for(int j=0;j<=n;j++){
                        h.count[t]=unit*j;
                        branch(h,t+1,2*j,mass*choose/(1<<n));
                        choose=choose*(n-j)/(j+1);
                    }
                };
                branch({},0,2/unit,1.);
            }
            call.path_dim.push_back(support[pid].size());
        }

        for(int c=0;c<C;c++){
            auto& ch=g.chromosomes[c];
            auto& edges=boundaries[c];
            for(auto it=edges.begin();it!=edges.end() && next(it)!=edges.end();it++){
                int lo=*it,hi=*next(it)-1;
                if(none_of(active[c].begin(),active[c].end(),[&](auto r){return r.first<=lo && hi<=r.second;})) continue;
                int trim=(hi-lo)/5;
                if(rng.bern(.42)) lo+=rng.randint(0,trim),hi-=rng.randint(0,trim);
                if(panel_id==11 && rng.bern(.08)) hi=lo;
                // A fraction of bins integrate across neighboring breakpoints.
                if(rng.bern(panel_id==4?.15:.045) && next(next(it))!=edges.end())
                    hi=*next(it)+(*next(next(it))-*next(it))/2;
                g.windows.push_back({ch.id,lo,hi,0,0,0,0});
            }
        }
        int W=g.windows.size();
        if(!W || W>200) continue;
        call.terms.resize(W);
        for(int i=0;i<W;i++){
            auto& w=g.windows[i];
            for(int pid=0;pid<P;pid++){
                Term term{pid,{}};
                for(auto z:spans[pid]){
                    auto iv=g.intervals[z.iv];
                    if(iv.chr!=w.chr) continue;
                    int lo=max({iv.lo,w.lo,z.dir>0?z.start:iv.lo});
                    int hi=min({iv.hi,w.hi,z.dir<0?z.start:iv.hi});
                    if(lo>hi) continue;
                    term.copies.resize(call.path_dim[pid]);
                    long long a=z.offset+abs(z.start-(z.dir>0?lo:hi)),b=a+hi-lo+1;
                    for(int k=0;k<call.path_dim[pid];k++){
                        auto& h=support[pid][k];
                        for(int t=1;t<=3;t++){
                            long long cnt=call.path_class[pid]?h.count[t-1]*(b-a):h.covered(t,h.len[t],a,b);
                            term.copies[k][2*t-2+iv.hap]+=double(cnt-(b-a))/(w.hi-w.lo+1);
                        }
                    }
                }
                if(!term.copies.empty()) call.terms[i].push_back(move(term));
            }
        }
        if(!bounded(call,chr_to_idx)) continue;

        for(auto& row:priors){
            double u=rng.uni()*accumulate(row.begin(),row.end(),0.);
            int k=0;
            while(k+1<(int)row.size() && u>=row[k]) u-=row[k++];
            call.path_true_state.push_back(k);
        }
        for(auto ch:g.chromosomes){
            int f=rng.bern(ch.flip);
            call.chr_true_phase.push_back(2*f+(f^rng.bern(g.phase_switch)));
        }
        int swap_late=rng.bern(g.swap_prior);
        vector<double> loss(C,1.);
        for(auto& v:loss) if(rng.bern(.32)) v=6.;
        g.late.resize(W);
        call.truth.resize(W);
        for(int i=0;i<W;i++){
            auto& w=g.windows[i];
            auto& d=call.truth[i];
            for(auto& term:call.terms[i]){
                auto& values=term.copies[call.path_true_state[term.pid]];
                for(int j=0;j<6;j++) d[j]+=values[j];
            }
            int c=chr_to_idx[w.chr],phase=call.chr_true_phase[c];
            double st=1.,sc=1.;
            if(panel_id==3 && c>0) st=2.3,sc=.68;
            if(panel_id==4) st=.62,sc=1.65;
            if(panel_id==9) st=rng.urange(.6,1.6),sc=rng.urange(.6,1.6);
            if(panel_id==11) {
                st=rng.bern(.5)?1.9:.68;
                sc=st>1?.74:1.86;
            }
            w.st=rng.urange(.83,1.46)*st;
            w.sc=rng.urange(.83,1.46)*sc*loss[c];
            w.total=d[0]+d[1]+rng.normal()*w.st;
            w.contrast=(phase>=2?-1:1)*(d[0]-d[1])+rng.normal()*w.sc;
            for(int j=0;j<2;j++){
                bool third=j^swap_late;
                double u=1+(third?d[4]:2*d[0]-d[2]);
                double v=1+(third?d[5]:2*d[1]-d[3]);
                double x=log((1+u+v)/3.),y=(phase%2?-1:1)*(u-v)/(1+u+v);
                double a=rng.urange(.21,.39)*st,b=rng.urange(.21,.39)*sc*loss[c];
                g.late[i][j]={w.chr,w.lo,w.hi,x+a*rng.normal(),y+b*rng.normal(),a,b};
            }
        }
        return call;
