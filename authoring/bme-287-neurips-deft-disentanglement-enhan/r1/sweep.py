import time
import sys,os
sys.path.insert(0,"/tests")
import verify_b as v,phantom_b as ph
for seed in map(int,sys.argv[1:]):
    v.COHORT_SPECS=ph.suite(seed)
    os.environ['VERIFIER_LOG_DIR']=os.environ['DEST']+'/'+str(seed)
    start=time.monotonic()
    v.main()
    with open(os.environ["VERIFIER_LOG_DIR"]+"/wall.txt","w") as f:
        print(round(time.monotonic()-start,3),file=f)
    print(seed,flush=True)
