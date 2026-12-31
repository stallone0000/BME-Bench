#include <algorithm>
#include <cmath>
#include <cstring>
using namespace std;

// Positions in the alignment lattice are cuts. Scale all paths against
// independent uniform observed bases, so end censoring is explicit.
constexpr int W=90;
struct Profile {
    // A, C, G, T, N, V occupy distinct low nibbles in ASCII.
    double m[16][W], ins[W], tail[W], initial[W];
    int a;
    void setup(const char*s,const unsigned char*q,int anchor){
        a=clamp(anchor,0,37);
        for(int j=1;j<W;j++){
            int h=q[j-1];
            double err=h<9?.72:h<=15?.047:h==16?.044:.0005;
            ins[j]=h<9?.41:h<=15?.038:.0006;
            for(char c:"ACGT") m[int(c)&15][j]=(c==s[j-1]? 4*(1-err):4*err/3)*(1-ins[j]-.019);
            m['N'&15][j]=1-ins[j]-.019;
            m['V'&15][j]=(m['A'&15][j]+m['C'&15][j]+m['G'&15][j])/3;
        }
        // Common suffix beyond a+41 cancels for every hypothesis.
        int z=a+41;
        tail[z]=1;
        for(int j=z-1;j>=0;j--)
            tail[j]=tail[j+1]*(m['T'&15][j+1]+ins[j+1])/.981;
    }
    void step(double*d,int base,int center,int band){
        int l=max(1,center-band),r=center+band;
        double prev=d[l-1];
        d[r+1]=0;
        d[l-1]=0;
        for(int j=l;j<=r;j++){
            double old=d[j];
            d[j]=prev*m[base&15][j]+.019*old+ins[j]*d[j-1];
            prev=old;
        }
    }
    void prefix(const char *b,double*d){
        // Last primer bases can already be missing at the left cut.
        const char *primer="CGATCT", *link="TCTTCAGCGTTCCCGAGA";
        for(int j=0;j<=a;j++) d[j]=1;
        for(int k=-14;k<24;k++){
            int base=k<-8?primer[k+14]:k<0?b[k+8]:k<18?link[k]:b[k-10];
            int center=a+k+1;
            if(center < -5) continue;
            step(d,base,center,5);
            if(center<=5) d[0]=k<0?1:0;
        }
    }
    double score(const char*u,const double*prefix){
        double d[W]={};
        copy(prefix+a+19,prefix+a+30,d+a+19);
        for(int k=0;k<9;k++) step(d,u[k],a+25+k,6);
        double sum=0;
        for(int j=a+27;j<=a+39;j++) sum+=d[j]*tail[j];
        return sum;
    }
};

extern "C" int scan(const char*s,const unsigned char*q,int a,const char*bar,int n,double*out){
    Profile p{};
    p.setup(s,q,a);
    for(int i=0;i<n;i++){
        double d[W]={};
        p.prefix(bar+14*i,d);
        out[i]=p.score("NNNNNNNVV",d);
    }
    return max_element(out,out+n)-out;
}

// Cache prefix messages at the inferred family barcode. Evaluate alternatives
// under the same boundary uncertainty rather than fixing a UMI substring.
extern "C" int evidence(const char*s,const unsigned char*q,int a,const char*b,Profile*p){
    p->setup(s,q,a);
    p->prefix(b,p->initial);
    double best=-1;
    int cuts=0;
    for(int l=p->a+19;l<=p->a+29;l++)
        for(int r=l+5;r<=min(l+13,p->a+40);r++){
            double v=p->initial[l]*p->tail[r]*pow(.22,abs(r-l-9));
            if(s[r-1]=='T') v*=.09;
            if(s[r-2]=='T') v*=.12;
            if(v>best) best=v,cuts=l*100+r;
        }
    return cuts;
}
extern "C" int size_bytes(){return sizeof(Profile);}
extern "C" int distance9(const char*x,const char*y){
    int d[16]={},n=strlen(y);
    for(int j=1;j<=n;j++) d[j]=j;
    for(int i=0;x[i];i++){
        int old=d[0]++;
        for(int j=1;j<=n;j++){
            int t=d[j];
            d[j]=min(old+(x[i]!=y[j-1]),min(d[j-1],t)+1);
            old=t;
        }
    }
    return d[n];
}
extern "C" void relative(Profile*p,const char*c,int n,double*out){
    double bg=max(1.e-90,p->score("NNNNNNNVV",p->initial));
    for(int i=0;i<n;i++)
        out[i]+=log(max(1.e-40,p->score(c+9*i,p->initial)/bg));
}

#include <array>
#include <string>
#include <vector>
using Umi = array<char,9>;

// Enumerate the one-edit neighbors of an observed UMI. Only two
// non-T terminal bases are permitted in the molecular alphabet.
static void variants(vector<Umi>& pool, const string& u){
    int n=u.size();
    auto put=[&](const string& x){
        if(x[7]=='T'||x[8]=='T') return;
        Umi key;
        memcpy(key.data(),x.data(),9);
        pool.push_back(key);
    };
    if(n==9 || n==8){
        for(int j=0;j<9;++j){
            string x=n==8 ? u.substr(0,j)+"A"+u.substr(j) : u;
            for(char c: {'A','C','G','T'}){
                x[j]=c;
                put(x);
            }
        }
    } else if(n==10){
        for(int j=0;j<10;++j) put(u.substr(0,j)+u.substr(j+1));
    }
}

// For one candidate spot, jointly score novel and catalogued UMIs.
// The library and previous-key arrays arrive in lexicographic order.
extern "C" int choose(const char* rows, int depth, const char* spot,
                      const char* library, const double* counts, int n,
                      const char* past, int npast, const double* arg,
                      double* result, char* keys){
    vector<Profile> profiles(depth);
    vector<Umi> pool(n);
    vector<string> observations;
    if(n) memcpy(pool.data(), library, 9*n);
    for(int i=0;i<depth;i++,rows+=241){
        int cuts=evidence(rows,(const unsigned char*)rows+120,(unsigned char)rows[240],spot,&profiles[i]);
        string u(rows+cuts/100, cuts%100-cuts/100);
        variants(pool,u);
        if(u.size()==9 && u[7]!='T' && u[8]!='T') observations.push_back(u);
        if(u.size()!=9){
            variants(pool,(u+"AA").substr(0,9));
            string x="AA"+u;
            variants(pool,x.substr(x.size()>9?x.size()-9:0));
        }
    }
    if(pool.empty()) return 0;
    sort(pool.begin(),pool.end());
    pool.erase(unique(pool.begin(),pool.end()),pool.end());
    vector<double> votes(pool.size(),0.);
    for(auto& p:profiles) relative(&p,(const char*)pool.data(),pool.size(),votes.data());
    double best=-INFINITY, donor=-INFINITY;
    const double score=arg[0], abundance=arg[1], end=arg[2], offset=arg[3], sigma=arg[4];
    int l=0,h=0;
    for(size_t i=0;i<pool.size();++i){
        const char *u=pool[i].data();
        while(h<npast && memcmp(past+9*h,u,9)<0) ++h;
        int copies=0;
        while(h<npast && !memcmp(past+9*h,u,9)) ++copies,++h;
        double value=votes[i]+score+min(1.5,copies*.8);
        if(l<n && !memcmp(library+9*l,u,9)){
            double linked=10.85-abundance+.5*log(counts[2*l]);
            // A catalogued neighbor also raises the prior for a novel
            // one-substitution variant, especially under capture dropout.
            bool neighbor = !observations.empty();
            for(const auto& obs: observations){
                int diff=0;
                for(int j=0;j<9;++j) diff += u[j]!=obs[j];
                if(diff!=1) neighbor=false;
            }
            if(neighbor) linked=min(linked,arg[5]-2.);
            if(counts[2*l+1]>=0){
                double width=end-counts[2*l+1], z=(width-offset)/sigma;
                double likelihood=width>=21 && width<=214?.08+(400/sigma)*exp(-.5*z*z):.0005;
                if(value+linked>donor){
                    donor=value+linked;
                    memcpy(keys+9,u,9);
                }
                linked+=log(likelihood);
                if(neighbor) linked=min(linked,arg[5]);
            }
            value+=max(0.,linked);
            ++l;
        }
        if(value>best){
            best=value;
            memcpy(keys,u,9);
        }
    }
    result[0]=best;
    result[1]=donor;
    return 1;
}
