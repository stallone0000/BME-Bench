from pathlib import Path
import sys
v=Path(sys.argv[1])
p=v/'grade.py'
s=p.read_text().replace('    x = x - x.mean(0)','    constant = np.ptp(x,axis=0)==0\n    x = x - x.mean(0)\n    x[:,constant] = 0')
s=s.replace('        scores = np.stack','''        digest = hashlib.sha256()
        for i,case in enumerate(cases):
            path = output/str(i)
            if not path.is_file() or path.is_symlink() or path.stat().st_size != 16*case[0].size:
                raise ValueError('invalid matrix transport')
            digest.update(path.read_bytes())
        scores = np.stack''')
s=s.replace('dict(regime=tab.tolist()', 'dict(digest=digest.hexdigest(),regime=tab.tolist()')
p.write_text(s)
p=v/'phantom.py'
s=p.read_text().replace('hit[:,keep],group,xy)','hit[:,keep],group,np.round(xy,9))')
p.write_text(s)
