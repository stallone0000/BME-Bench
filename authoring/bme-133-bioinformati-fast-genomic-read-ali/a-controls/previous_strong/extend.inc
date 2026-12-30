#include <queue>
#include <unordered_map>

// A node is an aligned base pair, indexed by read coordinate and offset.
// Its two suffix scores exclude that pair. The DAG's arc labels consist
// of one optional affine run followed by exactly one aligned pair.
namespace {
constexpr int width=2*BAND+1;
struct Node {
    double maxTail, sumTail, emit;
};
struct Prefix {
    double bound, product;
    int i,d;
    string ops;
    bool operator<(const Prefix& b) const { return bound<b.bound; }
};

struct Lattice {
    int n,m;
    vector<Node> cells;
    double gap[33];

    Lattice(const Read& q,const string& r,const Library& lib,int h):
        n(q.bases.size()),m(r.size()),cells(n*width) {
        gap[16]=1;
        for(int k=1;k<=16;k++) {
            gap[16+k]=lib.open[h]*max(pow(.21,k-1),.04*pow(.73,k-1));
            gap[16-k]=gap[16+k]*pow(.25,k);
        }
        for(int i=n-1;i>=0;--i) {
            double err=pow(.1,(q.qual[i]-33)*.1);
            for(int d=max(0,8-i);d<=min(16,m+7-i);++d) {
                int j=i+d-8;
                Node& v=at(i,d);
                double p=r[j]==q.bases[i];
                if(r[j]=='C')
                    p=(1-lib.conv[h])*p+lib.conv[h]*(q.bases[i]=='T');
                v.emit=q.bases[i]=='N'? .25 : p*(1-err)+(1-p)*err/3;
                if(i==n-1 && j==m-1) v.maxTail=v.sumTail=1;
                else edges(i,d,[&](int,int,double factor,const Node& u) {
                    v.sumTail+=factor*u.sumTail;
                    v.maxTail=max(v.maxTail,factor*u.maxTail);
                });
            }
        }
    }
    Node& at(int i,int d) { return cells[width*i+d]; }

    template<class F> void edges(int i,int d,F visit) {
        int j=i+d-8;
        if(i+1>=n || j+1>=m) return;
        for(int e=max(0,d+i+2-n);e<=min(16,d+m-2-j);++e) {
            int a=i+1+max(0,d-e);
            const auto& child=at(a,e);
            visit(a,e,gap[16+e-d]*child.emit,child);
        }
    }

    double partition() {
        return at(0,8).emit*at(0,8).sumTail;
    }

    // Group paths by first divergence. Only a prefix with enough
    // remaining potential to affect the export enters the frontier.
    void enumerate(unordered_map<string,Weights>& rows) {
        auto start=at(0,8);
        priority_queue<Prefix> todo;
        todo.push({start.maxTail*start.emit,start.emit,0,8,"M"});
        double cutoff=start.maxTail*start.emit*.0001;
        for(int rank=0;rank<48 && !todo.empty();rank++) {
            Prefix u=todo.top();
            todo.pop();
            while(u.i<n-1) {
                int a=-1,b=-1;
                double edge=0,best=-1;
                edges(u.i,u.d,[&](int i,int d,double f,const Node& v) {
                    if(f*v.maxTail>best) {
                        a=i; b=d; best=f*v.maxTail; edge=f;
                    }
                });
                edges(u.i,u.d,[&](int i,int d,double f,const Node& v) {
                    double bound=u.product*f*v.maxTail;
                    if(d==b || bound<cutoff) return;
                    string s=u.ops;
                    s.append(abs(d-u.d),d>u.d?'D':'I');
                    s+='M';
                    todo.push({bound,u.product*f,i,d,move(s)});
                });
                u.ops.append(abs(b-u.d),b>u.d?'D':'I');
                u.ops+='M';
                u.product*=edge;
                u.i=a;
                u.d=b;
            }
            rows.try_emplace(move(u.ops));
        }
    }

    double score(const string& ops) {
        int i=-1,d=8,last=8;
        double x=1;
        for(char c:ops) {
            if(c=='I') ++i,--d;
            if(c=='D') ++d;
            if(c=='M') {
                x*=at(++i,d).emit*gap[16+d-last];
                last=d;
            }
        }
        return x;
    }
};
}

Extension mb_extend(const Library& l,const Read& q,const string& r) {
    Lattice a(q,r,l,0),b(q,r,l,1);
    Extension ext;
    ext.total={a.partition(),b.partition()};
    unordered_map<string,Weights> paths;
    a.enumerate(paths);
    b.enumerate(paths);
    for(auto& it:paths) {
        const string& p=it.first;
        ext.rows.push_back({p,{a.score(p),b.score(p)}});
    }
    return ext;
}
