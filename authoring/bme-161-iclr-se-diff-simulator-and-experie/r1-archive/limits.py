from pathlib import Path
task=Path(__file__).resolve().parents[2]/"tasks"/Path(__file__).resolve().parent.name
rows = {
    'pooled': [5.68,.282,4.38,5.51,7.6,2.42],
    'cable_reseat': [5.4,.282,4.25,5.06,7.16,2.45],
    'slow_front_end': [5.98,.278,4.58,5.98,7.95,2.4],
    'motion_dropout': [5.84,.29,4.47,5.63,7.75,2.43],
    'axis_excursion': [5.88,.293,4.56,5.71,8.12,2.53],
}
p=task/'tests/run_verifier.py'
s=p.read_text()
s=s[:s.index("POOLED_LIMITS =")]+"POOLED_LIMITS = dict(zip(METRIC_KEYS, "+str(rows['pooled'])+"))\nREGIME_LIMITS = {\n"+''.join("    "+repr(k)+": dict(zip(METRIC_KEYS, "+str(r)+")),\n" for k,r in list(rows.items())[1:])+"}\n\n"+s[s.index("MAX_MEMORY_MIB ="):]
p.write_text(s)
contract=task/'environment/CONTRACT.md'
s=contract.read_text().split('| Scope |')[0]
s+='''| Scope | Voltage | Slew | Atrial | Late | Outage | Guidance |
|---|---:|---:|---:|---:|---:|---:|
'''
for k,row in rows.items():
    s+='| '+k.replace('_',' ').capitalize()+' | '+' | '.join(map(str,row))+' |\n'
contract.write_text(s)
