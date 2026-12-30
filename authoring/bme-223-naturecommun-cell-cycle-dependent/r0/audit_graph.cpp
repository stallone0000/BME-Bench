#include "path.hpp"
Probabilities infer(const Genome &g){
    vector<int> seen(g.bp.size());
    int rings=0,bridges=0,linear=0;
    for(auto &p:g.paths){
        assert(p.nodes.size()%2==0);
        assert(p.edges.size()+!p.is_circle==p.nodes.size());
        int hits=0,tels=0;
        for(int i=0;i<p.nodes.size();i++){
            int node=p.nodes[i];
            auto b=g.bp[node];
            assert(!seen[node]++ && b.path_ID==p.id);
            tels+=b.is_end;
            if(i<p.edges.size()){
                auto e=g.edges[p.edges[i]];
                assert(e.path_ID==p.id);
                assert(e.type==(i%2?VAR:INTERVAL));
                assert((e.is_inverted?e.junc_id2:e.junc_id1)==node);
                assert((e.is_inverted?e.junc_id1:e.junc_id2)==p.nodes[(i+1)%p.nodes.size()]);
                if(e.is_centromeric) hits++;
            }
        }
        assert(hits==p.n_centromere);
        int sites=0;
        for(auto s:g.sites) if(g.bp[s.interval*2].path_ID==p.id){
            sites++;
            auto a=g.intervals[s.interval];
            assert(s.after>=a.lo && s.after<a.hi);
            assert(s.after<CENT_STARTS[a.chr]-1 || s.after>CENT_ENDS[a.chr]);
        }
        if(hits) {
            assert(tels==1 && hits==1 && sites>0 && !p.is_circle);
            bridges++;
        }else{
            assert(!sites && tels<=1);
            if(p.is_circle) rings++;
            else linear++;
        }
    }
    for(int i:seen) assert(i==1);
    assert(rings && linear && bridges==g.chromosomes.size()*2);
    cout<<rings<<" "<<linear<<" "<<bridges<<"\n";
    return {};
}
