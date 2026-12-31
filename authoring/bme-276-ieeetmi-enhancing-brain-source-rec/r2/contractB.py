from pathlib import Path
r=Path(__file__).resolve().parent
t=r.parents[2]/'tasks'/r.parent.name
p=t/'environment/CONTRACT.md'
s=(r/'first/CONTRACT.md').read_text()
s=s.replace('With the session fault probability','With the event regime’s fault probability')
i=s.index('There are four acquisition regimes')
j=s.index('## Acceptance',i)
s=s[:i]+'''The eight sessions span two anatomical geometries, each used four times. G is in [0.35,0.5]. The target width interval is fixed within a session. Session parameters, segmentation, regime membership, true maps and interference realizations are withheld. Inputs include only the arrays and fixed operators described above.

Four unmarked acquisition regimes occur within **every** train. Assign five bursts and three quiet events to each regime by independent uniform random partitions of the burst and quiet positions in that train. Each regime has its own R, C, contact fault probability and noise fraction interval. Stratify the fractions separately across the 160 events of each regime within a session. The channel profile, segment gains and pickup pattern do not change with these regime labels.

* Reference emphasizes pre-amplifier fluctuations with R = 1.30, C = 0.65, fault probability 0.35 and fractions in [0.12,0.28].
* Pickup emphasizes cable interference with R = 0.70, C = 1.30, fault probability 0.45 and fractions in [0.15,0.30].
* Contact emphasizes electrode faults with R = 0.75, C = 0.80, fault probability 0.80 and fractions in [0.15,0.29].
* Noise emphasizes independent sensor noise with R = 0.60, C = 0.70, fault probability 0.40 and fractions in [0.24,0.39].

'''+s[j:]
s=s.replace('For each metric average its eligible events equally within a session (all 640 for Current, Transport and Peak), then sessions equally within a regime. The pooled result averages all eight session means equally.', '''Compute each regime score by averaging equally over eligible events of that regime in each session, then equally across the eight sessions. Each session contributes 160 events per regime for Current, Transport and Peak, 60 for Quiet and 100 for Burst. For the pooled score average all eligible events within each session regardless of regime, then average the eight session means equally.''')
s=s.split('\nReference emphasizes reference noise.')[0].rstrip()+'\n'
s=s.replace('Sparse','Noise').replace('It excludes all coherent interference and calibration bias.', 'It excludes background activity, coherent interference and calibration bias.')
s=s.replace('There β has','At those positions β has').replace('an independent standard normal vector', 'a vector of independent standard normals')
p.write_text(s)
p=r/'calibrate.py'
s=p.read_text().replace('# Independent hidden','# Eight acquisition')
p.write_text(s)
p=r/'evidence.py'
s=p.read_text()
i=s.index('regime={')
j=s.index('def receipt(',i)
s=s[:i]+'''ids=set(re.findall(r'dict\\(id="(.*?)"',src))
assert len(ids)==8
'''+s[j:]
i=s.index('            vals=[')
j=s.index('            for key,c',i)
s=s[:i]+'''            assert set(s['sessions'])==ids
            vals=[row if g=='Pooled' else row['by_stress'][g] for row in s['sessions'].values()]
            if g=='Pooled':
                for row in vals:
                    for key in axes:
                        assert abs(row[key]-statistics.mean(v[key] for v in row['by_stress'].values()))<1.e-12
'''+s[j:]
p.write_text(s)
