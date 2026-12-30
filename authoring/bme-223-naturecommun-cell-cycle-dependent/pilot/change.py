from pathlib import Path
p=Path('tests/grader.cpp')
s=p.read_text().replace('2026123000ULL','0x58d6bb97092234afULL')
s=s.replace('struct CallTruth {','''using Marks = array<int,3>;
struct CallTruth {
    vector<vector<Marks>> signal;''')
s=s.replace('    ct.path_class.resize(P);','''    // One tagged arm, one linear product and a third distinct derivative.
    // Pool selection depends on geometry alone. Keep a separate truth table
    // for each probe, including repeated occurrences along reversed walks.
    g.pools.clear();
    vector<array<vector<int>,3>> groups(C);
    for(const path& p:g.paths) {
        int iv=p.nodes[0]/2;
        if(p.n_centromere) for(int k=0;k<(int)p.nodes.size();k+=2)
            if(g.edges[p.nodes[k]/2].is_centromeric) iv=p.nodes[k]/2;
        groups[chr_to_idx[g.intervals[iv].chr]][p.n_centromere?0:p.is_circle?2:1].push_back(p.id);
    }
    ct.signal.assign(P,{});
    vector<int> tag(P,-1);
    for(auto& group:groups) {
        for(auto& ids:group) shuffle(ids.begin(),ids.end(),rng);
        if(group[0].size()<2 || group[1].empty()) continue;
        int third=group[2].empty()?group[0][1]:group[2][0];
        array<int,3> ids{group[0][0],group[1][0],third};
        shuffle(ids.begin(),ids.end(),rng);
        Pool pool{};
        for(int j=0;j<3;j++) {
            const auto& path=g.paths[ids[j]];
            vector<Probe> candidates;
            bool arm=!path.n_centromere;
            for(int k=0;k<(int)path.nodes.size();k+=2) {
                int v=path.nodes[k], i=v/2;
                auto [c,h,l,r]=g.intervals[i];
                if(g.edges[i].is_centromeric){
                    arm=true;
                    if(v%2) r=CENT_STARTS[c]-1;
                    else l=CENT_ENDS[c]+1;
                }
                if(arm && l<=r) candidates.push_back({i,randi(rng,l,r)});
            }
            pool.probe[j]=candidates.at(randi(rng,0,(int)candidates.size()-1));
            tag[path.id]=pool.probe[j].pos;
        }
        g.pools.push_back(pool);
    }
    assert(!g.pools.empty());
    ct.path_class.resize(P);''')
# match tagged chromosome/homolog as well as position
s=s.replace('vector<int> tag(P,-1);','vector<Probe> tag(P,Probe{-1,-1});').replace('tag[path.id]=pool.probe[j].pos','tag[path.id]=pool.probe[j]')
s=s.replace('ct.row_sizes[pid] = n_states;', 'ct.row_sizes[pid] = n_states;\n            ct.signal[pid].resize(n_states);')
s=s.replace('for (const auto& seg : arm) {\n                    int ci', '''for (const auto& seg : arm) {
                    auto probe=tag[pid];
                    if(probe.interval>=0 && seg.lo<=probe.pos && probe.pos<=seg.hi) {
                        auto iv=g.intervals[probe.interval];
                        if(iv.chr==seg.chr && iv.hap==seg.hap) ct.signal[pid][s][t_idx]++;
                    }
                    int ci''')
s=s.replace('int64_t cut2 = (L1 * g.q2) / 100;', '''int64_t cut2 = (L1 * g.q2) / 100;
                    int64_t old=total_len(arm0);
                    bool healed=b1 && abs(old-cut2)<=L1/4;
                    if(healed) cut2=old;''')
s=s.replace('int64_t cut3 = (L2 * g.q3) / 100;', '''int64_t cut3 = (L2 * g.q3) / 100;
                        vector<int64_t> scars;
                        if(b2) scars.push_back(L1);
                        if(b1 && (b2 || old<cut2)) scars.push_back(old);
                        if(b1 && b2 && old>cut2) scars.push_back(2*L1-old);
                        pair<int64_t,int64_t> best{L2/4+1,0};
                        for(auto j:scars) best=min(best,make_pair(abs(j-cut3),j));
                        if(best.first<=L2/4) cut3=best.second;''')
s=s.replace('auto arm3 = apply_fold','auto arm3 = healed ? arm2 : apply_fold')
s=s.replace('priors[s] = states[s].prob;', '''{
                priors[s] = states[s].prob;
                ct.signal[pid][s]={states[s].n1,states[s].n2,states[s].n3};
            }''')
s=s.replace('    ct.true_d.resize(W);','''    for(auto& pool:g.pools) for(auto probe:pool.probe) {
        int id=g.bp[2*probe.interval].path_ID;
        auto x=ct.signal[id][ct.true_path_state[id]];
        pool.early+=x[0];
        pool.slot[ct.true_H]+=2*x[0]-x[1];
        pool.slot[1-ct.true_H]+=x[2];
    }
    ct.true_d.resize(W);''')
s=s.replace('    ct.base_d.assign', '    ct.base_d.assign')
s=s.replace('    ct.true_d.resize(W);','    ct.true_d.resize(W);')
i=s.index('\n}',s.index('static void write_call'))
s=s[:i]+"""
    os << g.pools.size() << '\\n';
    for(auto pool:g.pools) {
        for(auto x:pool.probe) os << x.interval << ' ' << x.pos << ' ';
        os << pool.early << ' ' << pool.slot[0] << ' ' << pool.slot[1] << '\\n';
    }"""+s[i:]
s=s.replace('static bool parse_and_score_panel(','''static double residual=0;
static bool parse_and_score_panel(''')
s=s.replace('        if (panel_idx < 6) {','''        double num=0,den=0;
        vector<pair<double,double>> fit;
        for(auto pool:ct.g.pools) {
            array<double,3> m{};
            for(auto probe:pool.probe) {
                int id=ct.g.bp[2*probe.interval].path_ID;
                for(int s=0;s<ct.row_sizes[id];s++) for(int t=0;t<3;t++)
                    m[t]+=pred[id][s]*ct.signal[id][s][t];
            }
            residual=max(residual,abs(m[0]-pool.early));
            double delta=pool.slot[1]-pool.slot[0];
            fit.emplace_back(2*m[0]-m[1]-pool.slot[0],delta);
            fit.emplace_back(m[2]-pool.slot[1],-delta);
        }
        for(auto [y,x]:fit) num+=x*y,den+=x*x;
        double alpha=den?clamp(num/den,0.,1.):0;
        for(auto [y,x]:fit) residual=max(residual,abs(y-alpha*x));
        if (panel_idx < 6) {''')
s=s.replace('setprecision(10) << fixed','setprecision(17)').replace('setprecision(15)','setprecision(17)')
s=s.replace(r'\"ok\": true, \"panel\"',r'\"ok\": true, \"residual\": \" << verifier::residual << \", \"panel\"')
s=s.replace('2000);\n        for (int i = 0; i < 2000;', '4000);\n        for (int i = 0; i < 4000;').replace('calls\\": 2000','calls\\": 4000')
# shape only stress must also obey Gaussian law
s=s.replace('finalize_truth_and_obs(rng, res, 10.0);','finalize_truth_and_obs(rng, res, 1.0);').replace('Extreme outlier observations (10-sigma) -> numerical stability (no NaN/Inf/0-sum!)','Mixed geometry with a second draw')
p.write_text(s)
