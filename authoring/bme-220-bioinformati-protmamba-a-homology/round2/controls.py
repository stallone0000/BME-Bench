from pathlib import Path
import shutil
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
c=a/'a-controls'
src=t/'solution'
for name in ['strong_competent_baseline','standalone_bypass','decoupled_or_static','integer_only']:
    if not (a/'round2/original'/name).exists():shutil.move(c/name,a/'round2/original'/name)
    d=c/name
    shutil.copytree(src,d,dirs_exist_ok=True)
    p=d/'kernel.cpp'
    s=p.read_text()
    sh=(src/'solve.sh').read_text()
    if name=='strong_competent_baseline':
        s=s.replace('W=256','W=384').replace('stop+3','stop+2').replace('3*full,18','3*full,20').replace('3*full,29','3*full,32')
        i=s.index('            for(int t=n-1;')
        j=s.index('        for(int start=',i)
        s=s[:i]+'''            for(int t=0;t<n;t++){
                // Two-step receding quadratic terminal model with a persistent
                // disagreement charge to hedge the next mode transition.
                Matrix h{};
                for(int l=0;l<2;l++) for(int k=0;k<6;k++){
                    Vec diff{};
                    diff.v[6*l+k]=1.;
                    diff.v[12+3*l+k%3]=-1.;
                    h.add(38.,diff);
                }
                h.h[18][18]=3.;
                for(int r=std::min(n-1,t+2);r>t;r--) h=backward(h,data[p*n+r],w[r]);
                suffix[p*n+t]=h;
            }
'''+s[j:]
    if name=='standalone_bypass':
        token="sed -i '/^def compress("
        sh=(c/'r3_bypass/solve.sh').read_text().split(token)[0]+token+sh.split(token)[1]
    if name=='integer_only':
        s=s.replace('if((a==1 && next.used[0]==4)||(b==1 && next.used[1]==4)) continue;', 'if(a==1 || b==1) continue;')
    if name=='decoupled_or_static':
        p.unlink()
        sh=sh.split('    payload =')[0]+'''    # Greedily maximize local squared-error reduction under both port limits.
    x=stream[:,:,0]
    codes=(2*np.rint(x)).astype(np.int8)
    gain=np.abs(x-np.rint(x))-.25
    for pair in range(6):
        capacity=np.zeros(n,dtype=int)
        records=np.zeros((tiles,2),dtype=int)
        scores=gain[:,2*pair:2*pair+2].ravel()
        for i in np.argsort(-scores):
            if scores[i]<=0: break
            t,l=divmod(i,2)
            if records[t//32,l]>=4 or capacity[t:t+8].max()>=2: continue
            capacity[t:t+8]+=1
            records[t//32,l]+=1
            codes[t,2*pair+l]=int(np.floor(x[t,2*pair+l]))*2+1
    q = np.zeros'''+sh.split('    q = np.zeros')[1].split('def quantize')[0]+'PY\n'
    else:
        p.write_text(s)
    (d/'solve.sh').write_text(sh)
