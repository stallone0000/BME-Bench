from workloads import generate
import numpy as np
import wall
def forward(case,m,p):
    order=p.argsort()
    return wall.sweep(case,m,p[order])[order.argsort()]
case,_=generate(6,forward)
for name in ['/scripts/original.py','fit.py']:
    src=open(name).read().replace('return transfer(case,np.r_[ans.x[:7],mode])','return ans.cost, mode, np.setdiff1d(np.arange(N),good), ans.x[:7]')
    exec(src)
    print(name,identify(case))
