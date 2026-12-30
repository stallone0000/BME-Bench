from pathlib import Path
import sys
a=Path(__file__).resolve().parent
name,width=sys.argv[1:3]
params=list(map(float,sys.argv[3:])) or [.55,1.,2.,340.,1.8,36.,20.,.05,.15]
dst=a/'a-controls'/name
dst.mkdir(exist_ok=True)
cpp=(a/'b-controls/r1/tuned_beam.cpp').read_text()
if len(params)>9:
 cpp=cpp.replace('                    nx.cost =', '''                    // Charge each delayed observation at its source state.
                    if(t>=11 && (t-11)%8==0 && t+16<N) {
                        bool preview = (t%16==11);
                        auto& c0f=s0[t+16].c;
                        auto& c1f=s1[t+16].c;
                        double p0=0, p1=0;
                        for(int d=0;d<3;d++) {
                            p0+=c0f[d]*(preview ? nx.st.u0[d] : nx.st.v0[d]);
                            p1+=c1f[d]*(preview ? nx.st.u1[d] : nx.st.v1[d]);
                        }
                        sc+=params[preview?9:10]*(p0*p0+p1*p1);
                    }
                    nx.cost =''')
(dst/'tuned_beam.cpp').write_text(cpp)
orig=(a/'r2/old/solution/solve.sh').read_text()
s=orig[:orig.index('    # Short bursts')]+f'''    import ctypes as ct
    from pathlib import Path
    fn=ct.CDLL(str(Path(__file__).with_name('beam.so'))).solve_tuned_coupled_beam
    fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*6
    fn.restype=None
    check=((tail==4)|(np.arange(n)%32==31)).astype(np.uint8)
    params=np.array({params},np.float64)
    codes=np.empty((n,12),np.int8)
    fn(n,{width},*(x.ctypes.data for x in (stream,check,read,tail,params,codes)))
'''+orig[orig.index('    q = np.zeros'):orig.index('def quantize')]+'''PY
g++ -O3 -std=c++17 -pthread -fPIC -shared /solution/tuned_beam.cpp -o beam.so
'''
(dst/'solve.sh').write_text(s)
(dst/'solve.sh').chmod(0o755)
