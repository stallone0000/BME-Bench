#define main audit_main
#include "audit.cpp"
#undef main
Library lib{6,20,1,.3,{.1,.98},{.004,.02}};
Read r{"TNCAGGT","BB?@+?I"};
vector<Locus> loc={{0,1,{"CCGGTT","CCGGTT"}},{3,.4,{"TCGGTT","CCGGTG"}}};
bool load_batch(Batch& b) {
    static bool done;
    if(done) return false;
    done=true;
    b.panel.lib=lib;
    b.reads.resize(960,{{r,r}});
    b.candidates.resize(960,loc);
    return true;
}
int main(){
    vector<string> ps;
    auto walk=[&](auto& self,string p,int i,int j)->void{
        if(i==7 && j==6 && p.back()=='M') ps.push_back(p);
        if(i<7&&j<6)self(self,p+"M",i+1,j+1);
        if(i<7&&p.back()!='D')self(self,p+"I",i+1,j);
        if(j<6&&p.back()!='I')self(self,p+"D",i,j+1);
    };
    walk(walk,"M",1,1);
    ofstream output("ans");
    for(int k=0;k<960;k++)output<<"3 0 MIMMMMM MIMMMMM 0 MIMMMMM MMIMMMM 3 MMMIMMM MMMMIMM\n";
    output.close();
    map<string,array<Real,2>> rows,loci;
    Real z=0,h=0;
    for(auto& x:loc) for(int state:{0,1}){
        Model a(lib,state,r,x.ref[0]),b(lib,state,r,x.ref[1]);
        for(auto& u:ps)for(auto& v:ps){
            string id=to_string(x.id);
            bool take=x.id==0?(u=="MIMMMMM"&&(v=="MIMMMMM"||v=="MMIMMMM")):(u=="MMMIMMM"&&v=="MMMMIMM");
            Real w=x.prior*(state?lib.mix:1-lib.mix)*a.path(u)*b.path(v);
            z+=w;h+=take*w;
            for(int j=0;j<=int(take);++j){
                loci[id][j]+=w;
                rows[id+"L"+u][j]+=w;
                rows[id+"R"+v][j]+=w;
            }
        }
    }
    Real m=1,v=0,t=0;
    for(auto& [id,w]:rows){
        if(w[1]>0)m-=w[0]/z/2;
        v+=abs(w[0]/z-w[1]/h)/4;
    }
    for(auto& [id,w]:loci)t+=abs(w[0]/z-w[1]/h)/2;
    char name[]="ans";char* argv[]={nullptr,name};
    audit_main(2,argv);
    cout<<1-h/z<<' '<<m<<" 3 5 "<<t<<' '<<v<<endl;
}
