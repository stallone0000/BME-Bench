import scans
import numpy as np

check = scans.check_coverage
def audit(p, valid, hits, sigma, drift, encoder):
    check(p, valid, hits, sigma, drift, encoder)
    ok = valid & ~hits
    on = valid.any(2)
    a = np.pad(p, ((0,0),(0,0),(1,1)))
    g = (a[...,2:]-a[...,:-2])/2
    print(family, sigma[ok].min(), sigma[ok].max(), ok.mean(2)[on].min(),
          ok.mean(1).min(), np.linalg.norm(g*ok/sigma,axis=2)[on].min())
    if family == 'large':
        def reject(reason, **changes):
            args = dict(p=p, valid=valid, hits=hits, sigma=sigma, drift=drift, encoder=encoder)
            args.update(changes)
            try:
                check(**args)
            except ValueError as e:
                assert reason in str(e), e
                print('Rejected', e)
                return
            raise AssertionError(reason)
        v = valid.copy()
        v[0,0] = np.arange(109)<6
        reject('view coverage', valid=v)
        v = valid.copy()
        v[:,:,7] = False
        reject('channel coverage', valid=v)
        v = valid.copy()
        v[0,:,7] = False
        reject('channel coverage', valid=v)
        flat = p.copy()
        flat[0,0] = 0
        reject('sensitivity', p=flat)
        reject('noise', sigma=sigma*3)
        v = valid.copy()
        v[0,0] = False
        reject('locked', valid=v)
        d = drift.copy()
        d[0,0] = encoder[0,0]
        check(p,v,hits,sigma,d,encoder)
        print('Accepted correct lock')

scans.check_coverage = audit
print('family min_sd max_sd min_view_fraction min_channel_fraction min_sensitivity')
for i,plan in enumerate(scans.plans):
    family = plan[0]
    scans.scan(i)
