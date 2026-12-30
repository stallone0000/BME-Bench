#!/bin/bash
set -eu
bash /solution/solve.sh
cd /workspace
python3 - <<'PY'
from pathlib import Path
p=Path('/solution/balance.cpp')
s=p.read_text()
i=s.index('    void exchange')
j=s.index('    double objective',i)
s=s[:i]+'''
    // Exact conditional minimization for one graph, propagating all delayed
    // and ledger consequences through the rest of this commitment.
    void polish(int r,int field){
        change(rows[r],-1);
        prices();
        auto &site=a[field];
        site.envelope();
        double least=1e100;
        for(int k:site.candidates){
            State z=start[r];
            Path p{};
            double obj=site.cost(k);
            for(int i=0;i<n;i++){
                a[i].extend(z,p,i,i==field?k:rows[r].x[i]);
                obj+=2*(wf*a[i].residual[p.flow[i]]+wd*a[i].residual[p.div[i]]);
            }
            obj+=full.price[z.s]+quota[p.breach].price[z.s]+group[p.alert].price[z.s];
            if(obj<least-1e-10){least=obj; best=p;}
        }
        rows[r]=best;
        change(best,1);
    }
''' +s[j:]
i=s.index('            shuffle(e.order')
j=s.index('        double obj=e.objective',i)
s=s[:i]+'''
            vector<int> cells(n*K);
            iota(cells.begin(),cells.end(),0);
            shuffle(cells.begin(),cells.end(),e.gen);
            for(int c:cells) e.polish(c/n,c%n);
        }
''' +s[j:]
Path('coordinate.cpp').write_text(s.replace('trial<3','trial<6').replace('sweep<7','sweep<10'))
PY
g++ -O3 -std=c++17 -shared -fPIC coordinate.cpp -o balance.so
