#define main grade_main
#include "check.cpp"
#undef main
#include <cassert>
int main(){
    Library l{6,30,2,.2,{0,.9},{.002,.04}};
    Read r{"ANTCGTT","$II+KKK"};
    for(int h:{0,1}){
        Model m(l,h,r,"ACTCGT");
        double z=0;int n=0;
        auto visit=[&](auto&& self,string s,int i,int j)->void{
            if(!i&&!j){if(s.back()=='M'){z+=m.score(s);++n;}return;}
            if(i&&j)self(self,s+'M',i-1,j-1);
            if(i&&s.back()!='D')self(self,s+'I',i-1,j);
            if(j&&s.back()!='I')self(self,s+'D',i,j-1);
        };
        visit(visit,"M",6,5);
        cout<<n<<" "<<abs(z/m.sum()-1)<<endl;
        assert(abs(z/m.sum()-1)<1e-12);
        for(string bad:{"","MIMD","MIDMMMMM","MDIMMMMM","MIM","MM!M","MMMMMMMMM"}){
            try{m.score(bad);assert(false);}catch(runtime_error&){}
        }
    }
}
