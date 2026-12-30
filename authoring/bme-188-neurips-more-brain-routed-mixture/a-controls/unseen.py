"""Private seed substitution only. Execute the actual verifier."""
import sys
sys.path.insert(0, '/tests')
import verify_bme188 as v
import phantoms_hidden as ph
base = int(sys.argv[1])
specs = v.scored_subject_specs()
v.scored_subject_specs = lambda: [(r, name, j, base+1000*r+17*j, cfg) for r,name,j,_,cfg in specs]
def component():
    _, _, w = ph.make_component_subject()
    loc, scan, _ = ph.make_subject(base-1, ph._BASE_CFG)
    return loc, scan, w
v.make_component_subject = component
sys.exit(v.main())
