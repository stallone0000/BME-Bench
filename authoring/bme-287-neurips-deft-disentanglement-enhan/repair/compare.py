from score import eval_variant,limits,Path,np
src=Path('/solution/estimator.py').read_text()
def tune(src,gamma=.45,width=.108,stretch='.27+4.3',frac=.045,phase=.085,noise=.0012,fat=2.2):
    return (src.replace('    style = style.clip',f'    content *= 1-{gamma}*np.exp(-(content/{width})**2)\n    style = style.clip').replace('.27+4.3',stretch).replace('.045*np.minimum',f'{frac}*np.minimum').replace('.085*np.diff',f'{phase}*np.diff').replace('.0012',str(noise)).replace('dist/2.2',f'dist/{fat}'))
base=tune(src,.39,.11,'.21+4.1',.045,.14,.00035,1.1)
for name,new in [
('joint',base),
('phase',base.replace('0.14*np.diff','0.18*np.diff')),
('active',base.replace('.42*np.roll','.25*np.roll').replace('.65*np.maximum','.48*np.maximum')),
('smooth',base.replace('0.39*np.exp','0.48*np.exp').replace('0.11)**2','0.14)**2')),
('boost',base.replace('0.045*np.minimum','0.08*np.minimum')),
('tail',base.replace('1.6*np.log','1.15*np.log').replace('0.00035','0.00015').replace('dist/1.1','dist/.7')),
('strong',base.replace('.21+4.1','.12+3.5').replace('.32,1.8','.19,1.8').replace('.00055','.00024')),
('gain',base.replace('.05*(obs-content)', '.012*(obs-content)').replace('5*excess','1.5*excess').replace('.4*shock','.2*shock'))]:
    score=eval_variant(new,range(8,12))
    print(name,'\n',np.round(100*(1-score/limits),1),flush=True)
