from pathlib import Path
p=Path('solution/inference.py')
a=Path(__file__).parent
s=(a/'pilot_oracle.py').read_text()
s=s[:s.index('def identify')]+(a/'identify.inc').read_text()+s[s.index('def trajectory'):]
s=s.replace('H, contact,','H, offset, contact,')
s=s.replace('    rhs = J.transpose', '''    y = r['y'].copy()
    cut = M//2
    width = L-int(r['gap'][0])
    valid = np.zeros((B, L), bool)
    for b, start in enumerate(offset):
        y[b, cut:] = np.roll(y[b, cut:], start, axis=-1)
        valid[b, start:start+width] = True
    rhs = J.transpose''').replace("(r['y']/r['sigma']", "(y/r['sigma']")
s=s.replace('    idx = np.arange(2*n)', '''    lost = J[:, cut:]
    diag.reshape(B, L, d, d)[:] -= (~valid)[..., None, None]*(lost.transpose(0, 2, 1)@lost)[:, None]
    idx = np.arange(2*n)''')
s=s.replace('contact = identify(r, H)','offset, contact = identify(r, H)')
p.write_text(s)
baseline=s.replace('spatial_only=False','spatial_only=True')
(a/'a-controls/strong.py').write_text(baseline)
