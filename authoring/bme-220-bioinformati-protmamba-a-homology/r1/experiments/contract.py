from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text().split('## Numerical acceptance')[0]
s=s.replace('# Protein context archive contract','# Progressive protein context archive contract')
s=s.replace('five means','six means').replace('in each family.', 'in each family. Do not mutate caller inputs.').replace('The batch call must return','Use the returned IDs and positions directly, including when a return value changes during integration testing. The batch call must return')
s=s.replace('The verifier can vary the returned signal in integration checks.', '''The verifier can alter the returned signal in integration checks. This includes changing X within [−7,7], injecting exact integers, permuting B and C components and changing A within (0,1). Archive validity and excursion checks still apply. A change of key or signal that makes the legal decoded ranges disjoint must change the bytes.''')
s=s.replace('Use at most two CPU threads and keep the total run within 3 GiB and 600 seconds including verification.', '''Use at most two CPU compute threads. The CPU-only container has 4096 MiB memory and 8192 MiB storage. The verifier allows 580 seconds from the start of its main function through scoring, including imports, builds during import, integration probes and replay. The outer timeout is 600 seconds. The larger of self and child peak RSS reported by getrusage must be at most 3 GiB (3145728 KiB). The implementation period is 3600 seconds.''')
s=s.replace('The archive has exactly', 'There is only one archive. The preview reader has access to the nibbles alone. The full reader also uses the refinement words. The archive has exactly')
p.write_text(s)
