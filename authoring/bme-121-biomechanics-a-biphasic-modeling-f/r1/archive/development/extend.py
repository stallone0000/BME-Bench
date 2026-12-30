from pathlib import Path
a=Path(__file__).resolve().parents[1]
p=a.parents[1]/'tasks'/a.name/'tests/bench.py'
s=(a.parents[1]/'easy-pool'/(a.name+'__round-0')/'tests/bench.py').read_text()
s=s[:s.index('    return case,m')]
s=s[:s.index('loads =')]+'''SEED = 418351
axes = 'geometry flux uptake pressure radial hoop'.split()
mean_cap = np.array([.5,.5,.45,1.,1.25,1.2])
cap = np.array([.65,.65,.65,1.25,1.3,1.45])
families = ['luminal_capture','outer_capture','rapid_fixation','slow_washout']
# Matched pair per regime. Rates are per second and per unit concentration.
kinetics = [
 [.018,.005,.94], [.022,.008,1.34],
 [.006,.023,1.47], [.007,.017,.89],
 [.019,.021,1.44], [.023,.017,1.17],
 [.005,.008,1.08], [.008,.005,1.42]]
''' +s[s.index('# radius'):]
s=s[:s.index(' (.315')].rstrip(',\n')+']\n'+s[s.index('arr = np'):]
s=s.replace('rng=np.random.default_rng(813021+i)','''rng=np.random.default_rng(SEED+i)
    a,h=np.array([a,h])*rng.uniform(.99,1.01,2)
    m=np.r_[np.array(m[:7])*rng.uniform(.98,1.02,7),m[7]]
    kin=np.array(kinetics[i])*rng.uniform(.93,1.07,3)
    T=rng.uniform(max(T-.35,5),min(T+.35,11))''')
p.write_text(s)
