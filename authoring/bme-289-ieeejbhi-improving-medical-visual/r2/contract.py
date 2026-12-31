from pathlib import Path
import sys
t=Path(sys.argv[1])
p=t/'environment/CONTRACT.md'
s=p.read_text()
s=s[:s.index('### Paired reconstruction')]+Path('paired.md').read_text()+'\n'+s[s.index('## Fixed readout'):]
s=s.replace('Local distortion,','The centroid can also be offset from its mount by up to about three pixels. This site-specific bias depends on lung, orientation and elongation and is small for circular inserts. Local distortion,')
s=s.replace('one simultaneous acquisition run','one acquisition run with interleaved programs')
s=s.replace('The slot capacity check uses float32.', 'The reader and slot capacity check use float32.')
s=s.replace('Each site invokes','The inputs are the only available data. The evaluation runs in a 4096 MiB container with no GPU. Each site invokes')
s=s.replace('Upper triangle','Upper triangle')
p.write_text(s)
