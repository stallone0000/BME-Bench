import sys
sys.path.insert(0,'/tests')
import stress
import verify_b

seed = 8192 if not sys.argv[1].startswith('oracle_fresh') else 98432027
if sys.argv[1].startswith("oracle_pilot_"):
    seed = int(sys.argv[1].split("_")[-1])
verify_b.COHORT_SPECS = stress.specs(seed)
verify_b.generate_cohort = stress.generate_cohort

# Compare every native float32 adapter output, including unrounded values.
import hashlib
digest = hashlib.sha256()
decode = verify_b._decode_and_score
def record(grid, prior, logp, c, s):
    for x in (grid,prior,logp):
        digest.update(x.tobytes())
    return decode(grid, prior, logp, c, s)
verify_b._decode_and_score = record
status = verify_b.main()
print("sha256", digest.hexdigest())
sys.exit(status)
