from pathlib import Path
from ast import literal_eval
base=Path(__file__).resolve().parent
root=base.parents[2]
name=base.parent.name
file=root/'tasks'/name/'environment/CONTRACT.md'
s=(root/'easy-pool'/(name+'__round-0')/'environment/CONTRACT.md').read_text()
s=s[:s.index('## Observations')]+(base/'observations').read_text()+'\n'+s[s.index('## Required'):s.index('## Binary')]+(base/'fair').read_text()
s=s.replace('# Optical pacing reconstruction','# Intermittent focal pacing in a cardiac sheet').replace('runs the transfer once','runs the transfer once for n=16').replace('The grader uses the original groups.', 'Keep the partition and tree traversal unchanged. The verifier uses the original groups.')
s=s.replace('fit within 3 GiB for the whole run','fit within 3 GiB including build, verifier and replay').replace('All clean, unblurred','All unblurred')
limits=[literal_eval(line.split('=')[1]) for line in (base/'gen').read_text().splitlines() if line.startswith(('POOL=','WORST='))]
for row in zip(['Core','Spill','Loss','Intact','Late','Charge'],*limits):
    s+='| %s | %s | %s |\n'%row
file.write_text(s+'\nReward is 1 only when every submission, interface, transfer, resource, replay and accuracy requirement passes. Otherwise reward is 0.\n')
