from pathlib import Path
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
p=t/'environment/CONTRACT.md'
s=p.read_text().split('## Operating envelope')[0].split('## Signal and feature interfaces')[0].rstrip()+'\n\n'+Path('bounds.md').read_text()+'\n## Signal and feature interfaces'+p.read_text().split('## Signal and feature interfaces')[-1]
s=s.replace('The same clip must have the same result in isolation.', 'Each worker startup and each clip call has 30 seconds. The verifier repeats one clip from each regime in reverse order in a fresh worker. Maximum absolute difference must be at most 1e-8 on each returned array. Results must also be independent of preceding calls.').replace('at most two CPU threads','at most two CPU threads')
p.write_text(s)
