from adapt_paths import *
s=Path('original_fit.sh').read_text()
s=s.replace('delta = (inv @ r).view_as(b)','delta = (inv @ r).view_as(b).masked_fill_(fixed,0.)')
s=s.replace('(5000.,46),(300000.,55),(1e7,50)','(5000.,35),(300000.,35),(1e7,32)')
s=s.replace('                preferred = (0,1,2,4)[p.epoch]','''                # Spending a write now stalls that bank on the next call.
                preferred = (0,1,1,4)[p.epoch]''')
put('solution/solve.sh',s)
