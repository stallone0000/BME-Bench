from pathlib import Path
import sys
src=Path(sys.argv[1]).read_text()
old="if m: p=np.clip(p+u(-.285,.285),-1,1)"
new="""if m:
                delta = u(-.29,.29)
                kind = (k+e)%4
                if kind == 1:
                    delta = .289*(-1)**m
                if kind == 2:
                    delta = .23*(1 if (m//3)%2 else -1) + .18*delta
                p = np.clip(p+delta,-1,1)
            if (k+e)%4 == 3:
                p = .72*np.sin(.29*m+phase)"""
assert old in src
Path('mixed/signals.py').write_text(src.replace(old,new).replace('805173','42177839'))
