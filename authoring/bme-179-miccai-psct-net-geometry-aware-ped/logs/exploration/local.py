from pathlib import Path
f=Path('tests/evaluate.py')
s=f.read_text().replace('0.0617','0.0607').replace('[0.0455, 0.0875, 0.093, 0.064, 0.026, 0.0283]','[0.044, 0.202, 0.212, 0.062, 0.0254, 0.0276]')
s=s.replace('    print("local failures"','''    # Regional safety accounts for boundary damage as well as focal error.
    local = metrics.copy()
    local[:, 1:3] += 2 * metrics[:, 3:4]
    print("worst", *local.max(axis=0))
    print("local failures"''').replace('metrics > worst','local > worst').replace('metrics <= worst','local <= worst')
f.write_text(s)
f=Path('environment/CONTRACT.md')
s=f.read_text().replace('Every pooled mean and every individual regime mean must be at or below the corresponding limit.', 'Pooled limits apply to those means without adjustment. For each regime, write H for its mean edge error. The two local bone checks also account for boundary damage. Add 2H to each of that regime’s mean excess and missing bone errors before comparing with their regime limits. The other four regime checks use the unadjusted regime means. Every comparison must be at or below its limit.').replace('0.0617 | 0.0875','0.0607 | 0.202').replace('0.0676 | 0.093','0.0676 | 0.212').replace('0.0455 |','0.044 |').replace('0.064 |','0.062 |').replace('0.026 |','0.0254 |').replace('0.0283 |','0.0276 |')
f.write_text(s)
