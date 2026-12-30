from pathlib import Path
target=Path('../../tasks')/Path.cwd().name
for path in [target/'solution/search.cpp',Path('a-controls/strong_competent_baseline/search.cpp')]:
 s=path.read_text().replace('|| x.r[j-1]+x.trim[j-1]>r','|| (abs(x.trim[j-1]-t)<=1 && x.r[j-1]+x.trim[j-1]>r)').replace('|| r>x.r[j+1]+x.trim[j+1]','|| (abs(x.trim[j+1]-t)<=1 && r>x.r[j+1]+x.trim[j+1])')
 s=s.replace('weights[1]=.45;weights[2]=4.;weights[3]=.065','weights[1]=2.;weights[2]=2.2;weights[3]=.032')
 if 'double anneal' in s:
    s=s[:s.index('            int j=pick(n),count')] + '''            int j=pick(n),end=j+1,delta=pick(2)?1:-1;
            // Extend a proposed step through any active slew constraints.
            int width=pick(3)?1:2+pick(5);
            while(end<n && end<j+width && x.r[end]<x.r[end-1])++end;
            while(j>0 && x.r[j]<x.r[j-1] &&
                 (abs(x.trim[j]+delta-x.trim[j-1])>1 ||
                  x.r[j]+x.trim[j]+delta>=x.r[j-1]+x.trim[j-1]))--j;
            while(end<n && x.r[end]<x.r[end-1] &&
                 (abs(x.trim[end-1]+delta-x.trim[end])>1 ||
                  x.r[end-1]+x.trim[end-1]+delta<=x.r[end]+x.trim[end]))++end;
            bool valid=true;
            for(int k=j;k<end;k++)if(abs(x.trim[k]+delta)>4)valid=false;
''' +s[s.index('            if(!valid)continue;'):]
    s=s.replace('gen<24','gen<20').replace('anneal(x,2000)','anneal(x,1150)').replace('anneal(x,25000)','anneal(x,12500)').replace('temp=.18','temp=.11')
 path.write_text(s)
p=target/'tests/audit.py'
p.write_text(p.read_text().replace('        if k:\n            require(levels','        require(np.all(np.abs(np.diff(trim[k:k+len(r)]))<=1), "trim slew")\n        if k:\n            require(levels'))
p=target/'environment/CONTRACT.md'
p.write_text(p.read_text().replace('The first range of the next sector','The range correction circuit has a slew limit. Within each sector, adjacent trims may differ by at most 1 mm in absolute value. This limit resets between sectors. The first range of the next sector'))
