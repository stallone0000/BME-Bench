"""Same verifier with an independent seed offset. No change to scoring."""
import sys
sys.path.insert(0,'/tests')
import verify_monitor as v
generate = v.generate_shift
offset = int(sys.argv[1])
def alternate(cfg,seed,**kw):
    return generate(cfg,seed+offset,**kw)
v.generate_shift = alternate
v.main()
