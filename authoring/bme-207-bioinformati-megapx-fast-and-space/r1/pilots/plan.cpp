// Balance the expected dispatch cost of one more bit across lanes.
static Layout pack(vector<Lane> lanes) {
    auto weight=[](const Lane& l){return l.words.size()*cbrt(l.labels.size());};
    sort(lanes.begin(),lanes.end(),[&](auto& a,auto& b){return weight(a)>weight(b);});
    Layout result;
    for(unsigned p=0;p<lanes.size();){
        unsigned end=min(p+64,unsigned(lanes.size()));
        double sum=0;
        for(unsigned i=p;i<end;i++) sum+=lanes[i].words.size();
        double best=1e30;
        Panel winner{};
        for(unsigned h=2;h<=4;h++){
            for(double density=4;density<=28;density+=.25){
                unsigned rows=clamp(unsigned(ceil(density*sum/(end-p))),1u,2000000u);
                double loss=0;
                for(unsigned i=p;i<end;i++){
                    double sat=-expm1(-double(h)*lanes[i].words.size()/rows);
                    loss+=pow(sat,h)*lanes[i].labels.size();
                }
                double cost=64*rows+2.*sum*h+(105*loss+.18*64*h)*sum/(end-p);
                if(cost<best){
                    best=cost;
                    winner={rows,h,{}};
                }
            }
        }
        for(;p<end;p++) winner.lanes.push_back(move(lanes[p]));
        result.push_back(move(winner));
    }
    return result;
}

static Layout makeLayer(const Bins& layer){
    return pack(factor(layer));
}

static void deduct(Bins& remaining,const Layout& layer){
    for(auto& panel:layer) for(auto& lane:panel.lanes) for(auto b:lane.labels){
        auto& keys=remaining[b];
        Keys diff;
        set_difference(keys.begin(),keys.end(),lane.words.begin(),lane.words.end(),back_inserter(diff));
        keys.swap(diff);
    }
}

Layout HIBF::partition(const Bins& bins) {
    if(!refresh) saved[0]=makeLayer(sources[0]);
    auto remaining=bins;
    deduct(remaining,saved[0]);
    if(refresh) deduct(remaining,saved[3-refresh]);
    for(unsigned s=1;s<=2;s++) if(!refresh || s==refresh) {
        Bins layer(bins.size());
        for(unsigned b=0;b<bins.size();b++){
            auto& a=remaining[b];
            auto& v=sources[s][b];
            set_intersection(a.begin(),a.end(),v.begin(),v.end(),back_inserter(layer[b]));
        }
        saved[s]=makeLayer(layer);
        deduct(remaining,saved[s]);
    }
    Layout result;
    for(auto& layer:saved) result.insert(result.end(),layer.begin(),layer.end());
    // Carry over incidences that were assigned to a now withdrawn record
    // but still have another live source.
    vector<Lane> spill;
    for(unsigned b=0;b<remaining.size();b++) if(!remaining[b].empty())
        spill.push_back({{b},move(remaining[b])});
    for(auto& panel:pack(move(spill))) result.push_back(move(panel));
    return result;
}
