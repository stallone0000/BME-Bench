from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
profiles=['Pooled','pressure','cascade','contention','drift']
families=['regime_valve_pressure','regime_escalation_cascade','regime_port_contention','regime_nonstationary_drift']
limits={
    'Annotation':[.0330,.0346,.0348,.0325,.0344],
    'Fact':[.0960,.1025,.1020,.0925,.0995],
    'Flow':[.0915,.1000,.1050,.0745,.1000],
    'Diversion':[.1160,.1210,.1230,.1090,.1250],
    'Breach':[1.300,1.340,1.340,1.270,1.415],
    'Handoff':[1.250,1.305,1.300,1.245,1.295],
}
for k,(p,*v) in limits.items():
    weights = [80,80,144,80]
    r = 1 if k in ("Breach","Handoff") else 2
    assert p**r < sum(w*x**r for w,x in zip(weights,v))/sum(weights)
p=t/'environment/CONTRACT.md'
s=p.read_text()
table='|Maximum loss|'+'|'.join(profiles)+'|\n|---|'+'---:|'*5+'\n'
for name,row in limits.items():
    table+='|'+name+'|'+'|'.join(f'{v:.4f}' for v in row)+'|\n'
p.write_text(s[:s.index('The pressure, cascade and drift')]+s[s.index('The pressure, cascade and drift'):].split('\n\n',1)[0]+'\n\n'+table+'\n'+s[s.index('Reward is binary'):])
p=t/'tests/engine.py'
s=p.read_text().split('POOLED_CEILINGS =')[0]
def line(i):
    return '{'+', '.join(f'"{k}": {v[i]:.4f}' for k,v in limits.items())+'}'
p.write_text(s+'POOLED_CEILINGS = '+line(0)+'\nREGIME_CEILINGS = {\n'+''.join(f'    "{name}": {line(i)},\n' for i,name in enumerate(families,1))+'}\n')
