from pathlib import Path
import sys
for path in [Path(sys.argv[1]+'/solution/receiver.py'),Path('a-controls/local.py')]:
    s=path.read_text().replace('    base = recon[0]','    recon /= np.sqrt(1+np.sum(recon**2,axis=2,keepdims=True))\n    base = recon[0]')
    s=s.replace('            shifts[:,0] = 0','''            # Resolve consensus clock slips against the master bank.
            shifts = np.clip(shifts-shifts[:,:1],-2,2)''')
    s=s.replace('def smooth(base, lead, weights, target):','def smooth(base, weights, target):').replace('smooth(base,None,out','smooth(base,out')
    path.write_text(s)
