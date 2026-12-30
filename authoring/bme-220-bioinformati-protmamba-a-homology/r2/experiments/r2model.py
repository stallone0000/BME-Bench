from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
old=a/'r2/old'
def edit(name,source=None):
 return (old/name).read_text()
s=edit('tests/verify_hidden.py').replace('Independent blind hidden verifier','Hidden verifier').replace('''        out["preview"] = float(np.mean(u2))
        out["full"] = float(np.mean(v2))''','''        for label, states, first in (("preview", U, 27), ("full", V, 35)):
            ticks = np.arange(first, N, 16)
            cache = (states[ticks - 16] * C[ticks]).sum(axis=2)
            out[label] = float(np.mean(cache**2)) if len(ticks) else 0.0''')
(t/'tests/verify_hidden.py').write_text(s)
s=edit('solution/kernel.cpp').replace('W=512','W=256')
s=s.replace('struct Step', '''// A cache sample has one scalar output per lane. Pull its read vector
// through the diagonal transitions, then enumerate the remaining short
// suffix of possible innovations. Dropping other costs gives a lower bound.
struct Cache {
    double axis[3]{};
    std::vector<double> residuals;
    int plane;
    double price;

    void setup(const Pair* data,int l,int t,int end,bool full,double weight) {
        plane=full?3:0;
        price=weight;
        for(int j=0;j<3;j++) axis[j]=data[end+16].s[l].c[j];
        residuals.push_back(0.);
        for(int i=end;i>t;i--){
            auto& s=data[i].s[l];
            double gain=0;
            for(int j=0;j<3;j++){
                gain+=axis[j]*s.b[j];
                axis[j]*=s.a[j];
            }
            int count=residuals.size();
            double f=s.x-std::floor(s.x);
            if(!f) continue;
            for(int k=0;k<count;k++){
                residuals[k]+=gain*f;
                residuals.push_back(residuals[k]-gain);
                if(full) residuals.push_back(residuals[k]-.5*gain);
            }
        }
        std::sort(residuals.begin(),residuals.end());
    }
    double estimate(const double* y,const double* shift) const {
        double x=0;
        for(int j=0;j<3;j++) x+=axis[j]*(y[plane+j]+shift[plane+j]);
        auto it=std::lower_bound(residuals.begin(),residuals.end(),x);
        double d=it==residuals.end()?1.e10:*it-x;
        if(it!=residuals.begin()) d=std::min(d,x-it[-1]);
        return price*d*d;
    }
};

struct Step''')
s=s.replace('Options opt(p);','''Options opt(p);
        int end=t+(11-t+16*n)%8;
        bool active=end>=11 && end+16<n && end-t<=5;
        Cache queries[2];
        if(active) for(int l=0;l<2;l++){
            bool full=end%16==3;
            queries[l].setup(data,l,t,end,full,2500.*(full?w[t].full:w[t].preview));
        }''').replace('(.46*w[t].preview+w[t].tail)*coarse+(w[t].full+w[t].tail)*fine','(.46+w[t].tail)*coarse+(1.+w[t].tail)*fine')
s=s.replace('+.46*w.preview','+.46').replace('+=.46*w.preview','+=.46').replace('+=w.full+w.tail','+=1.+w.tail')
s=s.replace('rank[l][k]=2*dot(g,s)+(used<=4 ? scarcity[used]:0);','''rank[l][k]=2*dot(g,s)+(used<=4 ? scarcity[used]:0);
                if(active){
                    double value=queries[l].estimate(y.v+6*l,s.v+6*l);
                    if(t==end) stage[l][k]+=value;
                    else rank[l][k]+=value;
                }''')
(t/'solution/kernel.cpp').write_text(s)
s=edit('solution/solve.sh').replace('    if read.any():','    if False:').replace('''            return np.column_stack([m.mean((0,2)),hand,switch.mean((0,2)),
                                    (z*z).mean(0),energy.mean(0).T/6])''','''            def cache(first, plane):
                idx = np.arange(first,n,16)
                output = (e[idx-16,plane]*stream[idx,:,7:]).sum(-1)
                return (output.reshape(-1,6,2)**2).mean((0,2))
            return np.column_stack([m.mean((0,2)),hand,switch.mean((0,2)),
                                    (z*z).mean(0),cache(27,0),cache(35,1)])''')
(t/'solution/solve.sh').write_text(s)
