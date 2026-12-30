from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
profiles=['Pooled','pressure','cascade','contention','drift']
families=['regime_valve_pressure','regime_escalation_cascade','regime_port_contention','regime_nonstationary_drift']
limits={
    'Annotation':[.0334,.0346,.0348,.0327,.0344],
    'Fact':[.0970,.1025,.1020,.0935,.0995],
    'Flow':[.0947,.1000,.1050,.0765,.1000],
    'Diversion':[.1180,.1210,.1230,.1110,.1250],
    'Breach':[1.310,1.340,1.340,1.270,1.415],
    'Handoff':[1.260,1.305,1.300,1.245,1.295],
}
for k,(p,*v) in limits.items():
    assert p < (sum(x*x for x in v)/4)**.5 if k not in ('Breach','Handoff') else p < sum(v)/4
p=t/'environment/CONTRACT.md'
s=p.read_text()
table='|Maximum loss|'+'|'.join(profiles)+'|\n|---|'+'---:|'*5+'\n'
for name,row in limits.items():
    table+='|'+name+'|'+'|'.join(f'{v:.4f}' for v in row)+'|\n'
p.write_text(s[:s.index('Four profiles')]+s[s.index('Four profiles'):].split('\n\n',1)[0]+'\n\n'+table+'\n'+s[s.index('Reward is binary'):])
p=t/'tests/engine.py'
s=p.read_text().split('POOLED_CEILINGS =')[0]
def line(i):
    return '{'+', '.join(f'"{k}": {v[i]:.4f}' for k,v in limits.items())+'}'
p.write_text(s+'POOLED_CEILINGS = '+line(0)+'\nREGIME_CEILINGS = {\n'+''.join(f'    "{name}": {line(i)},\n' for i,name in enumerate(families,1))+'}\n')
