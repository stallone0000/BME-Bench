from pathlib import Path
p=Path('solution/unet.inc')
s=p.read_text()
s=s.replace('        y, sigma, relative, patches, left, delta = features','''        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1, user_api='blas'):
            return self.reconstruct(model, features)

    def reconstruct(self, model, features):
        import numpy as np
        y, sigma, relative, patches, left, delta = features''')
s=s.replace('48 if final else 14','36 if final else 10')
s=s.replace('            if step >= 2:', '            if step == 6:').replace('                intensity = abs(((cleaned @ R)*next_bg[train]).sum(1))/sigma[:,0]', '''                # Distinguish off trials by the demixed background contrast
                # relative to the fitted target field, not by total energy.
                target = (J[:,:,:3] @ v[best][:,:3,:])[...,0] @ R
                intensity = abs(v[best][:,5,0])*unit / np.hypot(target.std(1), sigma[:,0])''')
s=s.replace('            z = (innovation*bg[train]).sum(1,keepdims=True)\n            z = np.where(active[:,None],v[best][:,5,:]*unit*np.sqrt(m)/sigma,z)','            z = v[best][:,5,:]*unit*np.sqrt(m)/sigma')
s=s.replace('            reliable = w[best]*active[:,None]', '            reliable = w[best]')
s=s.replace('            # Profile out the local moments and both interference amplitudes.', '            # Profile out the local moments and three interference amplitudes.')
s=s.replace('            energy = energy.reshape(batch,-1)','            energy = energy.reshape(batch,-1)')
p.write_text(s)
