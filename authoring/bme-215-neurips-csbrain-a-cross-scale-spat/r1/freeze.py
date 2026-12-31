from pathlib import Path
t=Path('../../tasks')/Path.cwd().name
src=Path('r1/initial')
s=(src/'tests/workloads.py').read_text().replace('REPLICATES = 5','REPLICATES = (10, 5, 5, 5, 5)')
(t/'tests/workloads.py').write_text(s)
s=(src/'tests/run_verifier.py').read_text().replace('            scores = []','            count = REPLICATES[rid]\n            scores = []')
s=s.replace('range(REPLICATES)','range(count)').replace('/ REPLICATES','/ count').replace('== REPLICATES','== count')
(t/'tests/run_verifier.py').write_text(s)
s=(src/'CONTRACT.md').read_text().replace('25 scored calls','30 scored calls').replace('Five regimes each contain five independent realizations','The posterior alpha regime contains ten independent realizations. Each of the other four regimes contains five independent realizations. Recordings are generated').replace('across the five recordings','across all recordings').replace('partial sum divided by five','partial sum divided by the full number of recordings for that regime')
s=s.replace('The circular convention applies only to synthesis of the stationary components.', 'This DFT convention concerns synthesis before storage.').replace('No state or information may pass between calls.', 'Do not carry recording-dependent state between calls.')
s=s.replace('1180 seconds','1480 seconds').replace('1200 second','1500 second')
(t/'environment/CONTRACT.md').write_text(s)
(t/'task.toml').write_text((src/'task.toml').read_text().replace('1200.0','1500.0'))
(t/'tests/test.sh').write_text((src/'tests/test.sh').read_text().replace('1180s','1480s'))
