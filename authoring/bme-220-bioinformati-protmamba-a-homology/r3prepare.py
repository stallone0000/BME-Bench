from pathlib import Path
import json, secrets, shutil,sys
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
suite=sys.argv[1]
out=a/'r3'/('tests-'+suite)
seedfile=a/'r3'/(suite+'.seed')
if not seedfile.exists(): seedfile.write_text(str(secrets.randbits(63))+'\n')
seed=int(seedfile.read_text())
shutil.copytree(t/'tests',out,dirs_exist_ok=True)
f=out/'verify_hidden.py'
s=f.read_text()
i=s.index('    families = []',s.index('def generate_scored_suite'))
j=s.index('    for regime, fid',i)
k=s.index('    mean_dens =',j)
s=s[:i]+f'''    # Choose the first valid draw in each stratum, checking only public input bounds.
    gen=np.random.default_rng({seed})
    for _ in range(100):
        families=[]
        chosen=[]
        for spec in specs:
            for _ in range(1000):
                seed,key=map(int,gen.integers(0,2**31,size=2))
                try:
                    draw([(*spec[:2],seed,key,*spec[4:])],families)
                except AssertionError as exc:
                    if 'out of' not in str(exc): raise
                    continue
                chosen.append((seed,key))
                break
        if len(families)==12 and .10<=np.mean([f["density"] for f in families])<=.12:
            print("Seeds and keys",chosen,flush=True)
            return families
    raise RuntimeError("input bounds")

def draw(specs,families):
'''+s[j:k]+s[s.index('def generate_boundary_cases',k):]
f.write_text(s)
print(out)
