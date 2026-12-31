from pathlib import Path
s=Path('r1/precompute-original').read_text()
s=s.replace('        result = np.empty','''        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1, user_api="blas"):
            return self._recover(gaussian_filter)

    def _recover(self, gaussian_filter):
        result = np.empty''')
s=s.replace('def register(fields, signal):','def templates(fields):')
a=s.index('    y = signal.reshape')
b=s.index('    gy,gx =',a)
c=s.index('    rhs = np.empty',b)
s=s[:a]+s[b:c]+'''    gram += np.eye(k)*.001
    return gram, gy, gx, dy, j, l


def register(fields, signal, cache):
    n,k,h,w = fields.shape
    gram, gy, gx, dy, j, l = cache
'''+s[a:b]+s[c:].replace('    gram += np.eye(k)*.001\n','')
s=s.replace('    A, coef = register(fields, signal-floor[:,None,None])','    cache = templates(fields)\n    A, coef = register(fields, signal-floor[:,None,None],cache)').replace('reshape(signal.shape).astype(np.float32))','reshape(signal.shape).astype(np.float32),cache)')
s=s.replace('    for _ in range(2):\n','')
a=s.index('        model =',s.index('def separate'))
b=s.index('    # Joint Fisher')
s=s[:a]+''.join(l[4:] for l in s[a:b].splitlines(True))+s[b:]
s=s.replace('    for step in range(5):','    observed = blocks(y)\n    for step in range(4):').replace('err = blocks(y)-total','err = observed-total').replace('(9,6,4,3,3)','(9,6,4,3)')
s=s.replace('    y = signal.reshape(n,-1)\n    base','    base')
Path('a-controls/fast/recovery').write_text(s)
