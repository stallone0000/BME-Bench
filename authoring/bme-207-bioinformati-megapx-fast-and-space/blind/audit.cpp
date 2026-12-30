#include "engine.hpp"
using namespace std;
static void check(bool ok, const char* message) {
    if(!ok) throw runtime_error(message);
}
static ifstream result;
uint32_t take(uint32_t hi=UINT32_MAX, uint32_t lo=0) {
    uint32_t x;
    result.read((char*)&x,4);
    check(result && x>=lo && x<=hi,"invalid field or early EOF");
    return x;
}

// Independent left-to-right budget enumeration, without row sorting.
struct Truth {
    int price[20][20];
    unordered_map<Key,Keys> cache;
    int loss;
    Truth(int t):loss(t){
        ifstream in("src/scores");
        string line;
        getline(in,line);
        string alphabet="ACDEFGHIKLMNPQRSTVWY";
        vector<int> columns;
        for(char c:line) if(isalpha(c)) columns.push_back(alphabet.find(c));
        for(int i=0;i<20;i++){
            char c; in>>c;
            auto j=alphabet.find(c);
            for(int k:columns) in>>price[j][k];
            int self=price[j][j];
            for(int& x:price[j]) x=self-x;
        }
    }
    void visit(Keys& out,Key x,int rem,Key acc,Key stride){
        if(stride==3200000){out.push_back(acc);return;}
        for(unsigned k=0;k<20;k++){
            int cost=price[x%20][k];
            if(cost<=rem) visit(out,x/20,rem-cost,acc+k*stride,stride*20);
        }
    }
    Keys expand(const string& s) {
        Keys out;
        for(size_t i=0;i+5<=s.size();i++){
            string_view w=string_view(s).substr(i,5);
            if(w.find('*')!=w.npos) continue;
            Key x=encode(w);
            auto [it,ins]=cache.try_emplace(x);
            if(ins) visit(it->second,x,loss,0,1);
            out.insert(out.end(),it->second.begin(),it->second.end());
        }
        sort(out.begin(),out.end());
        out.erase(unique(out.begin(),out.end()),out.end());
        return out;
    }
};

int main(int argc,char** argv) try {
    result.open(argv[1],ios::binary);
    Batch batch=readBatch(cin);
    unsigned B=batch.proteins.size();
    Bins bins;
    uint64_t edges=0, space=0, writes=0, reads=0, errors=0,words=0;
    Truth truth(batch.loss);
    for(auto& s:batch.proteins){
        bins.push_back(truth.expand(s));
        edges+=bins.back().size();
    }
    Layout layout;
    Bins cover(B);
    uint64_t used=0, links=0, peak=0;
    for(unsigned i=take(128,1);i;i--){
        Panel p{take(2000000,1),take(5,1),{}};
        peak=max<uint64_t>(peak,p.rows);
        space+=p.rows*64ull;
        reads+=64*p.hashes;
        for(unsigned j=take(64,1);j;j--){
            Lane l;
            unsigned a=take(B,1);
            for(unsigned k=0;k<a;k++) l.labels.push_back(take(B-1));
            unsigned m=take(3200000,1);
            used+=uint64_t(a)*m;
            check(used<=edges,"excess incidence");
            for(unsigned k=0;k<m;k++) l.words.push_back(take(3199999));
            sort(l.words.begin(),l.words.end());
            for(Key b:l.labels) cover[b].insert(cover[b].end(),l.words.begin(),l.words.end());
            space+=64+16*a;
            links+=a;
            writes+=uint64_t(m)*p.hashes;
            p.lanes.push_back(move(l));
        }
        layout.push_back(move(p));
    }
    for(unsigned i=0;i<B;i++){
        sort(cover[i].begin(),cover[i].end());
        check(cover[i]==bins[i],"incorrect reference cover");
    }
    cover.clear();
    check(space<=800000000,"index too large");
    vector<Filter> filters;
    for(auto& p:layout) filters.push_back(HIBF{}.buildSingleIBF(p));
    Keys totals(B), hits;
    unsigned accepted=0;
    for(auto& q:batch.queries){
        Keys raw(B),confirmed(B);
        for(Key x:q.words){
            words++;
            vector<bool> seen(B);
            for(unsigned i=0;i<layout.size();i++){
                uint64_t mask=filters[i].probe(x);
                while(mask){
                    auto& lane=layout[i].lanes[countr_zero(mask)];
                    mask&=mask-1;
                    bool real=binary_search(lane.words.begin(),lane.words.end(),x);
                    if(!real) errors+=lane.labels.size();
                    for(Key b:lane.labels){
                        seen[b]=true;
                        confirmed[b]+=real;
                    }
                }
            }
            for(unsigned b=0;b<B;b++) raw[b]+=seen[b];
        }
        unsigned sum=0;
        for(unsigned b=0;b<B;b++){
            unsigned hit=confirmed[b]*100>=q.percent*q.words.size();
            check(take()==raw[b]+256*hit,"assignment mismatch");
            totals[b]+=hit;
            sum+=hit;
        }
        hits.push_back(sum);
        accepted+=sum;
    }
    for(unsigned n:hits) check(take()==n,"query total");
    for(unsigned n:totals) check(take()==n,"reference total");
    check(result.peek()==EOF,"trailing bytes");
    cout<<space<<" "<<writes<<" "<<reads<<" "<<errors<<" "<<edges<<" "<<B<<" "<<words<<" "<<accepted<<" "<<peak<<" "<<links<<"\n";
} catch(exception& e) {
    cerr<<e.what()<<"\n";
    return 1;
}
