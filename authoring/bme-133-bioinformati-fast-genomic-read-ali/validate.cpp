#define main audit_entry
#include "audit.cpp"
#undef main
#include <functional>
#include <cassert>
#include <unordered_map>
// An exhaustive short-window check outside official evaluation.
int main() {
    Library lib{7,20,3,.35,{.1,.9},{.003,.019}};
    size_t paths=0,windows=0;
    for(int n=3;n<=11;n++) for(int m=3;m<=10;m++) {
        Read q{string("ANCTTAGTTCA").substr(0,n),string("F?:+%%;AACG").substr(0,n)};
        string t=string("GCCCATATTA").substr(0,m);
        vector<string> legal;
        function<void(int,int,string)> gen=[&](int i,int j,string s){
            if(abs(i-j)>8 || i>n || j>m) return;
            if(i==n || j==m) {
                if(i==n && j==m && s.back()=='M') legal.push_back(s);
                return;
            }
            gen(i+1,j+1,s+"M");
            if(s.back()!='D') gen(i+1,j,s+"I");
            if(s.back()!='I') gen(i,j+1,s+"D");
        };
        gen(1,1,"M");
        paths+=legal.size();
        auto ext=mb_extend(lib,q,t);
        for(int h=0;h<2;h++) {
            Measure a(lib,q,t,h);
            Real sum=0,peak=0,exported=0;
            for(auto& s:legal) {
                auto v=a.path(s);
                sum+=v;
                peak=max(peak,v);
            }
            for(auto& row:ext.rows) {
                auto v=a.path(row.ops);
                assert(fabsl(v-row.value[h])<v*1e-11L);
                exported=max(exported,v);
            }
            assert(fabsl(peak-exported)<peak*1e-11L);
            assert(fabsl(sum-a.sum())<sum*1e-11L);
            assert(fabsl(sum-ext.total[h])<sum*1e-11L);
        }
        ++windows;
    }
    Measure x(lib,Read{"ACT","???"},"ATC",0);
    for(auto s:{"MMDI","MIDM","MDIM","IXM","MMMM","MM","MXM",""}) {
        bool invalid=false;
        try { x.path(s); } catch(const runtime_error&){ invalid=true; }
        assert(invalid);
    }
    cout<<"exhaustive checks passed on "<<windows<<" windows, "<<paths<<" paths, two states, 8 invalid cases\n";
}
