from pathlib import Path
import os
p = Path(os.environ['t'])/'solution/motion.py'
s=Path('v4.py').read_text()
s=s.replace('60,25,12,8,6','145,90,60,40,28').replace('18,6,2,.7,.24,.12,.12,.12','45,18,6,2,1,.8,.8,.8,.8').replace('threshold = max(.52,2.5*.73**it)','threshold = max(.29,2.5*.67**it)').replace('260.*','110.*').replace('L += np.diag(.11*(m/6)**10)','L += (A.T@A)*(.002*(m/5)**10)')
s=s[:s.index('        return U@')] + '''        filt = U@np.diag(s**2/(s**2+2.7**2))@U.T
        # High-order modes have less sensitivity to bulk motion.
        smooth = U@np.diag([1.,.94,.42,.14,.10,.10])@U.T
        out = filt@raw
        mask = np.tile(np.array(MODES)[:,0]>1,2)
        out[:,mask] = (smooth@raw)[:,mask]
        return out
'''
p.write_text(s)
