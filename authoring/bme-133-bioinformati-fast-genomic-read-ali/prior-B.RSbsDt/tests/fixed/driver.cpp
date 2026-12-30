#include "panel.hpp"
#include <iostream>
#include <algorithm>

static string rc(string s) {
    reverse(s.begin(),s.end());
    for(char& c:s) c=string("TGCAN")[string("ACGTN").find(c)];
    return s;
}

bool load_batch(Batch& b) {
    int m,n;
    Library& l=b.panel.lib;
    if(!(cin>>m>>n>>l.span>>l.mean>>l.sd>>l.mix>>l.conv[0]>>l.conv[1]>>l.open[0]>>l.open[1])) return false;
    b.panel.frag.resize(m);
    for(auto& f:b.panel.frag) cin>>f.abundance>>f.dna;
    b.reads.resize(n);
    for(auto& p:b.reads) {
        for(auto& r:p.end) cin>>r.bases>>r.qual;
        p.end[1].bases=rc(p.end[1].bases);
        reverse(p.end[1].qual.begin(),p.end[1].qual.end());
    }
    if(!cin) throw runtime_error("incomplete panel");
    mb_anchor(b);
    return true;
}

#ifndef AUDIT
int main() {
    ios::sync_with_stdio(false);
    for (;;) {
        Batch b;
        if(!load_batch(b)) break;
        for(size_t i=0;i<b.reads.size();++i) {
            vector<Hit> hits;
            for(auto& x:b.candidates[i]) {
                Hit h{x,{}};
                for(int j=0;j<2;++j)
                    h.ext[j]=mb_extend(b.panel.lib,b.reads[i].end[j],x.ref[j]);
                hits.push_back(move(h));
            }
            auto list=mb_pair(b.panel.lib,hits);
            cout<<list.size()<<'\n';
            for(auto p:list) {
                auto& h=hits.at(p.hit);
                cout<<h.locus.id<<' '<<h.ext[0].rows.at(p.left).ops<<' '
                    <<h.ext[1].rows.at(p.right).ops<<'\n';
            }
        }
    }
}
#endif
