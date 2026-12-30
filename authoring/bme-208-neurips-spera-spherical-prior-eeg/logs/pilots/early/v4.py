from pathlib import Path
a=Path(__file__).parent
s=(a/'inference3.py').read_text()
s=s[:s.index('def identify')]+(a/'identify4.inc').read_text()+s[s.index('def trajectory'):]
Path('solution/inference.py').write_text(s)
baseline=s[:s.index('        U = dct')]+'''        strength, vec = np.linalg.eigh(sd**2*rho**lag)
        U = vec.T
        power = np.ones((length, H.shape[-1]))
'''+s[s.index('        h = H'):]
(a/'a-controls/strong.py').write_text(baseline)
s=(a/'phantom3.py').read_text().replace('M -= 3','M -= 4').replace('pop *= .28','pop *= .57').replace('gap = 7','gap = 10')
Path('tests/phantom.py').write_text(s)
