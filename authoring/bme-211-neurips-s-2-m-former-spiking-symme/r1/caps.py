from pathlib import Path
import sys,json
root=Path(__file__).resolve().parents[3]
task=root/'tasks'/Path(__file__).resolve().parents[1].name
pool = (.0384,.0426,.124,.0275,.0418,.076)
standard = (.0408,.045,.126,.0284,.0429,.0778)
caps={
   "slow_motion":standard,
   "low_range":(.0395,.0446,*standard[2:]),
   "asymmetric_shunts":(.0405,.0438,*standard[2:]),
   "blink_and_mains":(.0375,.041,.124,.0275,.042,.0765),
   "intermittent_link":(.0376,.042,.125,.0285,.042,.0765),
   "broadband_pickup":(.039,.0436,*standard[2:]),
}
labels=['Slow reference motion','Low gain','Asymmetric bridges','Blink and mains surge','Intermittent link','Broadband pickup']
for path in sys.argv[1:]:
    if path=='apply': continue
    data=json.load(open(path))
    print(path)
    def show(label,values,limit):
        print(label.ljust(20), ' '.join('%5.1f'%(100-100*x/y) for x,y in zip(values,limit)))
    show('Pooled',[v['value'] for v in data['pooled'].values()],pool)
    for key,record in data['regimes'].items():
        show(key,record['losses'].values(),caps[key])
if 'apply' not in sys.argv: quit()
axes='FMCESU'
def dic(t):
    return dict(zip(axes,t))
p=task/'tests/verify.py'
s=p.read_text()
i=s.index('POOLED_CAPS =')
j=s.index('RECEIVER_TIMEOUT_SEC =')
s=s[:i]+f'POOLED_CAPS = {dic(pool)}\nINDIVIDUAL_CAPS = {{\n'+''.join(f'    "{k}": {dic(v)},\n' for k,v in caps.items())+'}\n'+s[j:]
i=s.index('            mean_losses =')
i=s.index('            }\n',i)+14
j=s.index('            checks =',i)
s=s[:i]+'            ind_caps = INDIVIDUAL_CAPS[rname]\n'+s[j:]
p.write_text(s)
p=task/'environment/CONTRACT.md'
s=p.read_text().split('## Acceptance')[0]+'''## Acceptance

For each loss, average the ten recordings within a regime. Compare that regime mean against its own ceiling. Also average all six regime means and compare against the pooled ceiling. The regime describes the acquisition population. Its label and parameters beyond the supplied calibrations are withheld. No classification or regime identifier is required.

| Maximum permitted value | F | M | C | E | S | U |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
'''
for name,row in zip(['Pooled']+labels,[pool]+list(caps.values())):
    s+='| '+name+' | '+' | '.join(map(str,row))+' |\n'
s+='''
All 42 comparisons use unrounded values with inclusive upper bounds and no extra tolerance. A violation of any bound, frozen code restriction, interface or resource check, an exception or a timeout gives zero. Passing everything gives one.
'''
p.write_text(s)
