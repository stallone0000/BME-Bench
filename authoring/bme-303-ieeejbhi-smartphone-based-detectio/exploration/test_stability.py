import sys
sys.path.insert(0,'/tests')
import util.dataset as d
from pipeline import *
from phantom import case
base = open("util/dataset.py").read().split('    def recover(')[0]
variants=[]
for limit in [1.,.03,.025,.02,.015,.01,.005]:
    code = open("/variant").read().replace('.012)',str(limit)+')').replace('initial-.012','initial-'+str(limit))
    env = {}
    exec(base+code,env)
    variants.append(env['Recording']())
for i,seed,j in [(4,97821461,13),(11,815390,9)]:
    phone, scope, truth, masks = case(np.random.default_rng([seed,i,j]), i,j)
    clean,bg = Recording().align(truth)
    for rec in variants:
        wave = rec.recover(phone,scope)
        e = wave-clean
        print(i,j,np.round(np.sqrt((masks@(e*e))/np.maximum(masks@(clean*clean),1e-6)),5))
