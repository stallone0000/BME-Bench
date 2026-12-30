from pathlib import Path
s=Path('probe.sh').read_text()
s=s[:s.index('        proposals = []')]
s=s.replace('            mult = 2.', '            mult = 2. if method else 1.').replace('            if method>=4:\n                r = residual-residual.mean(0)\n','').replace(' + 2*(candidates[:,j]==dominant)',' + (2 if method else 0)*(candidates[:,j]==dominant)')
s=s.replace('            return value,p,frac','            return value,p,np.bincount(label,minlength=6).max()/n')
s+='''
        # In skewed samples the block fit may absorb a major population
        # shift. If the count deviance remains high, try a second mode
        # with a dominant-lineage prior during initialization only.
        value,p,major = recover(0)
        if value > .60 and major > .38:
            alternate,q,_ = recover(4)
            if alternate < value:
                p = q

'''
old=Path('before_fallback.sh').read_text()
s+=old[old.index('        # Improve count'):]
s=s.replace('method+1','prior_width+1').replace('def recover(method)', 'def recover(prior_width)').replace('if method else','if prior_width else')
out=Path.cwd().parents[2]/'tasks'/Path.cwd().parent.name/'solution/solve.sh'
out.write_text(s)
