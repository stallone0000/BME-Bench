from score import eval_variant,limits,Path,np
src=Path('/tools/detector.py').read_text()
def tune(gamma=.42,width=.13,frac=.06,phase=.12):
    return (src.replace('    style = style.clip',f'    content *= 1-{gamma}*np.exp(-(content/{width})**2)\n    style = style.clip').replace('.27+4.3','.21+4.1').replace('.045*np.minimum',f'{frac}*np.minimum').replace('.085*np.diff',f'{phase}*np.diff').replace('.0012','.00015').replace('dist/2.2','dist/.7').replace('1.6*np.log','1.15*np.log'))
base=tune()
for name,new in [('base',base),('suppress',tune(.5,.14,.07)),('tail',base.replace('.7)).sum(2)', '.48)).sum(2)').replace('1.15*np.log','1.*np.log')),('stretch',base.replace('.21+4.1','.12+3.5').replace('.32,1.8','.19,1.8').replace('.00055','.00024'))]:
    score=eval_variant(new,range(12))
    print(name,'\n',np.round(100*(1-score/limits),2),flush=True)
    np.savetxt('/results/'+name+'.txt',score)
