from pathlib import Path
t=Path('../../tasks')/Path.cwd().name
p=t/'tests/phantom.py'
s=p.read_text()
s=s[:s.index('pooled =')]+'''pooled = [.040, .0578, .00845, .000017]
ordinary = [.044, .062, .00935, .0000198]
high_pickup = [.044, .062, .0107, .0000198]
combined = [.058, .086, .0107, .0000245]
limits = [pooled, ordinary, high_pickup, high_pickup, ordinary, ordinary,
          combined, ordinary, ordinary, ordinary, high_pickup, ordinary, ordinary]
'''+s[s.index('n = np.arange'):]
p.write_text(s)
p=t/'environment/CONTRACT.md'
s=p.read_text().replace('Scored t, a and o come from independent replay on submitted z. Clean T, H and O use X','Electrode weights a and logits o come from independent replay on submitted z. Clean weights H and logits O use X')
s=s.replace('Apply each session ceiling separately to every regime, including the most severe combined disturbances. No regime label is provided to the monitor.', '''Eight ordinary sessions stress conductive bridging, transient faults, full outages, delay, bank loss, rebound, base gain dispersion or dense bridging with transients. Three high-pickup sessions emphasize larger eye or muscle excursions or both with stronger coupling. One combined session stacks dense bridging, both large witnesses, extended outages, wider bank loss and frequent faults. Apply the corresponding session limits separately to every subject. These are generator categories, with no regime label provided to the monitor.''')
s=s[:s.index('| Pooled |')]+'''| Pooled | 0.040 | 0.0578 | 0.00845 | 0.000017 |
| Ordinary session | 0.044 | 0.062 | 0.00935 | 0.0000198 |
| High-pickup session | 0.044 | 0.062 | 0.0107 | 0.0000198 |
| Combined session | 0.058 | 0.086 | 0.0107 | 0.0000245 |

'''+s[s.index('Reward is'):]
p.write_text(s)
