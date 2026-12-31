from pathlib import Path
T=Path.cwd().parents[1]/'tasks'/Path.cwd().name
s=Path('prototype.py').read_text()
s=s.replace('def reconstruct',Path('coarse.py').read_text()+'def reconstruct')
s=s.replace('solvent circulation','circulation')
s=s.replace('for a,b in [(x,zero),(zero,y)]:\n        i,j = (1.,0.) if a is x else (0.,1.)','for a,b,i,j in [(x,zero,1.,0.),(zero,y,0.,1.)]:')
s=s.replace('[.52,.38,.28,.20,.15,.105,.07,.045,.022,0,0,0,0]', '[.42,.26,.14,.08,.04,.27,.19,.12,.065,.025,0,0,0]')
s=s.replace('        lhs =','''        if step == 5:
            initialize_low(d,field,slab,gain,sigma,channels[0],theta)
        lhs =''')
s=s.replace('            dt,alpha', '''            if a == 0 and step < 5:
                continue
            dt,alpha''')
s=s.replace('weight *= [.004,.016,.065,.25,.60][step] if step<5 else 1.', 'weight *= [.05,.14,.45][step-5] if step<8 else 1.')
s=s.replace('        theta += delta','''        if step in (5,6):
            # Refine the selected basins before letting them change the field.
            delta[:P] = 0
        theta += delta''')
(T/'solution/reconstruct.py').write_text(s)
