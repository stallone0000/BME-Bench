from pathlib import Path
r=Path(__file__).resolve().parent
a=r.parent
t=a.parents[1]/'tasks'/a.name
eeg,unet=[(t/'solution'/(name+'.inc')).read_text() for name in ('EEG_forward_model','unet')]
def emit(name,left,right):
    script=a/'a-controls'/name
    script.write_text("""#!/bin/bash
set -eu
cd /workspace
sed -i '/# EDIT BELOW/q' EEG_forward_model.py
sed -i '/# EDIT BELOW/q' unet.py
cat >> EEG_forward_model.py <<'PY1'
"""+left+"\nPY1\ncat >> unet.py <<'PY2'\n"+right+'\nPY2\n')
    script.chmod(0o775)

# Rank-one sensor deflation after robust filtering. Re-estimate from
# scratch each iteration, under the latest calibration and fault mask.
s=unet.replace('            if step == 0:\n','').replace('                z = (cleaned @ R)', '            z = (cleaned @ R)').replace('                z /= np.maximum(z.std','            z /= np.maximum(z.std').replace('                bg = np.linalg.svd','            bg = np.linalg.svd')
s=s[:s.index('            z = v[best][:,5,:]*unit')] + s[s.index('            if step == 6:'):]
s=s.replace('            bg = next_bg*ratio\n','')
emit('strong_competent_baseline',eeg,s)

# Execute the complete oracle from the spatial stage with an identity
# conditioning wrapper. A quantitative-only verifier would accept this.
identity="""    def condition(self, volume, noise):
        return {'inverse': volume.clone(), 'sigma': noise.copy()}
"""
s=unet.replace('return self.reconstruct(model, features)',"prepared = self.prepare(model, features['inverse'], features['sigma'])\n            return self.reconstruct(model, prepared)")
s+='\n'+eeg.replace('from scipy.spatial','import numpy as np\n        from scipy.spatial').replace('def condition(self,','@staticmethod\n    def prepare(self,')
emit('standalone_bypass', identity,s)
