"""Finite draw order with one-pulse memory, and terminal carry with a static reservoir."""
from pathlib import Path
a=Path(__file__).resolve().parent.parent
s=(a.parent.parent/'tasks'/a.name/'solution/infer.inc').read_text()
one=s.replace('dest[i]+=fwd*q.old;', 'dest[j]+=fwd*q.old;').replace('tail[i]','tail[j]')
one=one.replace('and the terminal active copy.', 'and the latest fresh copy (one pulse memory).')
(a/'a-controls/strong.inc').write_text(one)
static=s[:s.index('        // State after each')]+'''        // Approximate the pool as a large sample with constant dosage.
        double run(const Genome& z,double posterior=0) {
            int n=pulses.size();
            Cell a[9]{},b[9]{},prob[8]{};
            double ll=0;
            a[0][0]=1;
            for(int t=0;t<n;t++){
                auto& p=pulses[t];
                double total=0;
                for(int j=0;j<D;j++) total+=(prob[t][j]=p.p.capture[z[j]]);
                for(int j=0;j<D;j++) prob[t][j]/=total;
                for(int i=0;i<D;i++) for(int j=0;j<D;j++){
                    auto q=p.tail[z[i]*K+z[j]];
                    double w=a[t][i]*prob[t][j];
                    a[t+1][i]+=w*q.old;
                    a[t+1][j]+=w*q.fresh;
                }
                double norm=std::accumulate(a[t+1].begin(),a[t+1].end(),0.);
                for(double& x:a[t+1]) x/=norm;
                ll+=std::log(norm);
            }
            if(posterior){
                b[n].fill(1.);
                for(int t=n-1;t>=0;t--){
                    auto& p=pulses[t];
                    for(int i=0;i<D;i++) for(int j=0;j<D;j++){
                        auto q=p.tail[z[i]*K+z[j]];
                        b[t][i]+=prob[t][j]*(q.old*b[t+1][i]+q.fresh*b[t+1][j]);
                    }
                    double norm=std::inner_product(a[t].begin(),a[t].end(),b[t].begin(),0.);
                    for(int i=0;i<D;i++) for(int j=0;j<D;j++){
                        auto& w=p.adj[z[i]*K+z[j]];
                        double k=posterior*a[t][i]*prob[t][j]/norm;
                        w.old+=k*b[t+1][i];
                        w.fresh+=k*b[t+1][j];
                    }
                    for(double& v:b[t]) v/=norm;
                }
            }
            return ll;
        }
'''+s[s.index('    };\n\n    using Batch'):]
(a/'a-controls/static.inc').write_text(static)
