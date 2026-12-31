from pathlib import Path
import ast, json
here=Path(__file__).resolve().parent
root=here.parents[1]/'tasks'/here.name
ver=(root/'tests/verify.py').read_text()
pooled,caps,safety=[ast.literal_eval(ver.split(key)[1].split(']')[0]+']') for key in ['LIMIT = ','CAP = ','np.array(peak) <= ']]
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
def read(name):
    text=(here/name).read_text().splitlines()
    data=json.loads(text[0])
    data['reward']=float(text[1])
    data['bytes']=int(text[2])
    assert data['passed']==data['reward']
    assert data['bytes'] < 3*2**30
    return data
def worst(r):
    return list(map(max,zip(*r['cases'])))
def margin(x,cap):
    return 100*(1-x/cap)
def numbers(xs):
    return ' | '.join(f'{x:.6f}' for x in xs)
def table(name,keys,bounds,x,y):
    print('### '+name+'\n')
    print('| Measure | Limit | Development | Margin | Comparison | Margin |')
    print('|---|---:|---:|---:|---:|---:|')
    for k,t,a,b in zip(keys,bounds,x,y):
        print(f'| {k} | {t} | {a:.6f} | {margin(a,t):.2f}% | {b:.6f} | {margin(b,t):.2f}% |')
    print()
def fail(r):
    return [sum(v>c for v,c in zip(case,caps)) for case in r['cases']]
def report():
    a,b,c,d,e,f,g,h=trials=[read(n) for n in ('dev1','dev2','fresh1','fresh2','blind1','blind2','holdout1','holdout2')]
    ctrl=[read(x+'.log') for x in controls]
    for r,s in [(a,b),(c,d),(e,f),(g,h)]:
        assert all(r[k]==s[k] for k in ('cases','pooled','peak','reward'))
    assert all(r['reward']==1 and r['seconds']<=120 for r in trials)
    assert all(r['reward']==0 for r in ctrl)
    print((here/'architecture.md').read_text())
    keys=['Forecast mm','Forecast degrees','Track mm','Track degrees','Change mm/s']
    for trial, label in ((g, 'independent holdout'),(c, 'first regression suite'),(e, 'second regression suite')):
        table('Pooled RMS on the '+label,keys,pooled,a['pooled'],trial['pooled'])
        table('Largest regime RMS on the '+label,keys,caps,worst(a),worst(trial))
        table('Absolute interlocks on the '+label,['Travel mm','Tool envelope mm','Change mm/s'],safety,a['peak'],trial['peak'])
    print('### Repetition and resource evidence\n')
    print('| Run | Reward | Verify seconds | 600 s ratio | Cgroup peak MiB |')
    print('|---|---:|---:|---:|---:|')
    for n,r in zip(['dev1','dev2','fresh1','fresh2','blind1','blind2','holdout1','holdout2']+controls,trials+ctrl):
        print(f"| {n} | {r['reward']} | {r['seconds']:.3f} | {600/r['seconds']:.2f}× | {r['bytes']/2**20:.2f} |")
    print('\nThe two runs within each suite match exactly across the 60 regime RMS values, five pooled RMS values, three recorded peaks and reward. Every oracle run passes the protected source, finite array, predicted component, speed, trio balance and peak checks. The clock measures verification including simulation, imports, calibration and planning. Cgroup peaks cover the whole container.\n')
    print('### Controls on development data\n')
    print('| Control | Forecast mm | Forecast ° | Track mm | Track ° | Change | Regimes failing ≥2 | Reward |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for n,r in zip(controls,ctrl):
        print(f"| {n} | {numbers(r['pooled'])} | {sum(x>=2 for x in fail(r))}/12 | {r['reward']} |")
    print('\nThe untouched hooks produce no bend increments or commands. The bypass adds a self-contained calibrated tip controller with no integration and so cannot change those scores. The static model fits a spool-to-bend map and uses a straight-arm pseudoinverse. The strong control uses load-scheduled regularized vector autoregression with both bend lags, velocity, encoder nonlinearities, all recurrent bands, nonlinear tendon features and a coupled differentiable preview optimizer with 36 iterations. The reference uses 32 plus up to 12 for high-risk plans.\n')
    print('| Regime | Strong forecast mm | Strong forecast ° | Strong track mm | Strong track ° | Strong change | RMS violations |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for j,(row,v) in enumerate(zip(ctrl[-1]['cases'],fail(ctrl[-1]))):
        print(f'| {j+1} | {numbers(row)} | {v} |')
    count=sum(i>=2 for i in fail(ctrl[-1]))
    assert count>=4
    assert sum(x>y for x,y in zip(ctrl[-1]['pooled'],pooled))>=2
    print('\nFull-precision results are in the eight run records and four control logs beside this report. The baseline test measures discrimination against implemented controls only. No live frontier model trial was performed.')
if __name__=='__main__':
    report()
