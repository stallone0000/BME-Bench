#define main hidden_main
#include "audit.cpp"
#undef main
// Tiny exhaustive path check against the unsplit checker.
int main(){
    mt19937 rng(60019);
    for(int it=0;it<500;it++){
        Read r{};
        r.m=1+rng()%6;
        auto letter=[&](){return "ACGTN"[rng()%5];};
        for(int i=0;i<r.m;i++){
            r.seq[i]=letter();r.ins[i]=5+rng()%40;r.del[i]=5+rng()%40;
            r.gap[i]=1+rng()%16;r.q[i]=4+rng()%39;
        }
        string h(2+rng()%5,'A');
        for(char& c:h)c=letter();
        long double z=0,ct=0;
        function<void(int,int,char,long double,int)> visit=[&](int i,int j,char st,long double p,int n){
            if(i==r.m){
                if(st!='D'){z+=p;ct+=p*n;}
                return;
            }
            auto pr=[](int Q){return powl(10.L,-Q/10.L);};
            auto ins=pr(r.ins[i]),del=pr(r.del[i]),q=pr(r.q[i]),g=pr(r.gap[i]);
            if(j<int(h.size())){
                bool eq=r.seq[i]==h[j]||r.seq[i]=='N'||h[j]=='N';
                visit(i+1,j+1,'M',p*(eq?1-q:q/3)*(st=='M'?1-ins-del:1-g),n);
                if(i>0&&st!='I')
                    visit(i,j+1,'D',p*pr(st=='M'?r.del[i-1]:r.gap[i-1]),n+(st=='D'));
            }
            if(st!='D')visit(i+1,j,'I',p*(st=='M'?ins:g),n+(st=='I'));
        };
        for(int j=0;j<int(h.size());j++) visit(0,j,'D',1,0);
        auto value=Ref(r).full(h);
        assert(abs(z-value.p)<=1e-12*z && abs(ct-value.g)<=1e-12*ct);
    }
    cout<<"500 enumerated pairs passed\n";
}
