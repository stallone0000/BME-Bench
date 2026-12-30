#define main audit_main
#include "audit.cpp"
#undef main
int main(){
    Read r{"TNCAGGT","BB?@+?I"};
    string s="CCGGTT";
    Library lib{6,20,1,.3,{.1,.98},{.004,.02}};
    for(int h:{0,1}){
        Model model(lib,h,r,s);
        int count=0;
        long double total=0;
        auto enumerate=[&](auto& self,string p,int i,int j)->void{
            if(i==7 && j==6 && p.back()=='M'){
                total+=model.path(p); count++;
            }
            if(i<7&&j<6)self(self,p+"M",i+1,j+1);
            if(i<7&&p.back()!='D')self(self,p+"I",i+1,j);
            if(j<6&&p.back()!='I')self(self,p+"D",i,j+1);
        };
        enumerate(enumerate,"M",1,1);
        cout<<count<<" "<<abs(total/model.total()-1)<<endl;
        require(abs(total/model.total()-1)<1e-12,"sum");
        for(auto p:{"","M","IMMMMMM","MMMMMMI","MIDIMMMMM","MZMMMMM","MMMMMMMM"}){
            try{model.path(p);return 1;}catch(runtime_error&){}
        }
    }
}
