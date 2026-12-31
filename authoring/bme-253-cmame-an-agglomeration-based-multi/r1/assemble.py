from pathlib import Path
here=Path(__file__).resolve().parent
t=here.parents[2]/'tasks'/here.parent.name/'tests'
s=(here/'bench.py').read_text()
s=s[:s.index('# diffusion')]+(here/'gen').read_text()+'\n'+s[s.index('def roll'):]
s=s[:s.index('def score')]+(here/'score').read_text()+'\n'+s[s.index('def main'):]
s=s.replace('inp,q,ref,m,a','inp,q,ref,m,a,faults').replace('score(est,q,states,ref)','score(est,q,states,ref,faults)').replace('main(658013994)','main(int(sys.argv[1]))')
s=s.replace('u=solve(mass@load,u)','''rhs=mass@load
        u=solve(rhs,u)
        if np.max(abs((mass@u-rhs).sum(axis=0)))>1.e-5:
            raise ValueError('insulated sheet balance')''')
s=s.replace("print('mean',avg",'''import json
        report=dict(seed=seed,metrics=['Core','Spill','Loss','Intact','Late','Charge'],regimes=metrics,pooled=avg.tolist(),worst=worst.tolist(),limits=[POOL,WORST],seconds=time.monotonic()-start)
        import hashlib
        report["output_sha256"]=hashlib.sha256(b"".join((out/f"{i}.bin").read_bytes() for i in range(len(CASES)))).hexdigest()
        report["reward"]=float(np.all(avg<=POOL) and np.all(worst<=WORST))
        Path("/logs/verifier/results.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report),flush=True)
        print('mean',avg''')
s=s.replace("start=time.monotonic()", "start=time.monotonic()\n    print('seed',seed,flush=True)")
(t/'bench.py').write_text(s)
(t/'test.sh').write_text((here/'test.sh').read_text().replace('bench.py;', 'bench.py "${1:-4186932}";'))
(t/'test.sh').chmod(0o755)
