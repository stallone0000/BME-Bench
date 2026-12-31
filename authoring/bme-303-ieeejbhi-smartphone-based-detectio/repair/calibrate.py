import sys
sys.path[:0]=['/workspace','/tests']
import synth_suite as suite
for seed in [30301,30302,30303]:
    print('seed',seed,flush=True)
    suite.MASTER_SEED=seed
    exec(open('/debug/probe.py').read())
