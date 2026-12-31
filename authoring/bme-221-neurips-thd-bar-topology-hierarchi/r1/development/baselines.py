from pathlib import Path
import os
s=Path(os.environ["t"]+'/solution/encoder.inc').read_text()
pre=s[:s.index("    age = model.age[rows]")]
end=s[s.index("def estimate("):].replace('    assimilate(model, rows, branches, mass)\n','').replace('rows, ll, branches','rows, ll')
pre=pre.replace(', []\n','\n')
def save(name, code):
    p=Path("a-controls")/name/"encoder.inc"
    p.write_text(pre+code+'''
    return rows, np.moveaxis(ll.reshape(len(rows),3,5,5,5,5,5),2,-1)


'''+end)
save("strong_competent_baseline",'''    # Random-walk variance allowed, no dependence on a potentially
    # obsolete estimate from before the last contact change.
    ll, _ = component(model,z,H,noise,field,model.gain[rows],model.var[rows],
                      np.ones(len(rows)))''')
save("decoupled_or_static",'''    # Independent monitor-only adaptive filter. Propagate uncertainty
    # into the neural observation covariance, no token feedback.
    age = model.age[rows]
    rho = .93**age
    m = rho[:,None]*model.gain[rows]
    v = rho[:,None,None]*model.var[rows] + (1-rho+.0025*age)[:,None,None]*np.eye(3)
    v += ((1-rho)/rho)[:,None,None]*m[:,:,None]*m[:,None,:]
    ll,_ = component(model,z,H,noise,field,m,v,np.ones(len(rows)))
    h = H[6:]
    k = v @ h.T @ np.linalg.inv(h @ v @ h.T + noise[:,6:,6:])
    model.gain[rows] = m + (k @ (z[:,6:]-m@h.T)[:,:,None])[:,:,0]
    model.var[rows] = v - k @ h @ v
    model.age[rows] = 0''')
