from pathlib import Path
import json, secrets, shutil,sys
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
suite=sys.argv[1]
out=a/'r2'/('tests-'+suite)
seedfile=a/'r2'/(suite+'.seed')
if not seedfile.exists(): seedfile.write_text(str(secrets.randbits(63))+'\n')
seed=int(seedfile.read_text())
shutil.copytree(t/'tests',out,dirs_exist_ok=True)
f=out/'verify_hidden.py'
s=f.read_text()
i=s.index('    scored_families: list')
j=s.index('    mean_density',i)
s=s[:i]+f'''    # Only select by the public length and coverage conditions, before compression.
    rng_suite = np.random.default_rng({seed})
    for _ in range(10000):
        scored_families = []
        chosen = []
        for reg_name, _, _ in regimes:
            for i in range(3):
                for _ in range(1000):
                    seed,key = map(int, rng_suite.integers(1, 2**31, size=2))
                    try:
                        item = _build_regime_family(reg_name, i, seed, key)
                    except AssertionError as exc:
                        if "moved_density" not in str(exc) and " N=" not in str(exc):
                            raise
                        continue
                    scored_families.append(item)
                    chosen.append((seed,key))
                    break
        if len(scored_families)==12 and 0.10 <= np.mean([f["meta"]["moved_density"] for f in scored_families]) <= 0.12:
            break
    print("Held-out seeds and keys",chosen,flush=True)
''' +s[j:]
f.write_text(s)
print(out)
