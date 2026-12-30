from pathlib import Path
t=Path('../../../tasks',Path.cwd().parent.name)
p=t/'tests/sim.py'
s=Path('pilot-sim.py').read_text()
s=s.replace('            acceptor = donor','''            # Enrich for homologous terminal exons with competing nearby
            # poly(A) sites. Keep unrestricted within-gene exchange too.
            if rng.random() < .79:
                exon, end = donor["iso"][-1]
                near = [m for m in options if m["iso"][-1][0] == exon
                        and 28 <= abs(m["iso"][-1][1]-end) <= 120]
                options = near or options
            acceptor = donor''')
s=s.replace('rng.normal(0, 9)','rng.normal(0, 7)').replace('rng.random() < .07:', 'rng.random() < .045:')
p.write_text(s)
