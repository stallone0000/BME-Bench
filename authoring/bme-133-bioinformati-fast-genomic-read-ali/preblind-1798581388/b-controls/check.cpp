#include "model.inc"
#include <cassert>
#include <functional>
int main(){
    Library lib{32,65,3,.45,{.02,.92},{.003,.036}};
    long runs=0;
    for(int n=2;n<=9;n++)for(int m=2;m<=9;m++)for(int h=0;h<2;h++){
        Model t({string("ACTNGCATG").substr(0,n),string(n,'I')},string("CCGATTCAG").substr(0,m),lib,h);
        Real sum=0;
        function<void(int,int,string)> visit=[&](int i,int j,string p){
            if(i==n-1&&j==m-1){sum+=t.weight(p+"M");runs++;return;}
            if(i<n-1&&j<m-1)visit(i+1,j+1,p+'M');
            if(i<n-1&&p.back()!='D')visit(i+1,j,p+'I');
            if(j<m-1&&p.back()!='I')visit(i,j+1,p+'D');
        };
        visit(1,1,"M");
        assert(fabsl(sum-t.total())<sum*1e-12L);
    }
    Model t({string(32,'A'),string(32,'I')},string(32,'A'),lib,0);
    for(auto p:{"","I","MD","DM","MM","MMXMM","MIDM","MDIM","MIIIIIIIIIMDDDDDDDDDM"}){
        try{t.weight(p);abort();}catch(int){}
    }
    cout<<runs<<" paths, 128 sums and 9 malformed paths checked\n";
}
