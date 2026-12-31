from pathlib import Path
import textwrap
s=Path('solution/restore.inc').read_text()
s=s.replace('np.linspace(-1,1,41)','np.linspace(-1.25,1.25,51)')
s=s.replace('        templates = (lead.T[:,None,:,None]*candidate[:,:,None,:]).reshape(s,len(shifts),-1)','''        base = lead.copy()
        rotations = np.linspace(-1,1,41)
        fields = np.stack([np.roll(base,d,axis=0) for d in (-1,0,1)])
        mix = np.maximum(1-abs(rotations[:,None]-np.arange(-1,2)),0)
        heads = (mix@fields.reshape(3,-1)).reshape(-1,e,s)
        norm = (heads**2).sum(1)[:,:,None]*(candidate**2).sum(2)
        templates = np.einsum('der,rhf->drhef',fields,candidate).reshape(3,s,len(shifts),-1)''')
s=s.replace('            ratio = ((templates@U)**2).sum(2)/(templates**2).sum(2)\n            choice = (ratio-.002*shifts**2).argmax(1)\n            D = templates[np.arange(s),choice]', '''            # The cap motion is common to all regions. Profile out tuning
            # for each displacement and reject one poorly observed region.
            if j == 4:
                projected = (mix@(templates@U).reshape(3,-1)).reshape(len(mix),s,len(shifts),-1)
                ratio = (projected**2).sum(3)/norm
                score = np.sort(ratio.max(2),axis=1)[:,1:].sum(1)
                rot = score.argmax()
                lead = heads[rot]
                choice = ratio[rot].argmax(1)
                D = design(candidate[np.arange(s),choice])''')
s=s.replace('max(.13,vals[0]*2.5)','max(.11,vals[0]*2.2)').replace('max(vals[0]*2.8,.13)','max(vals[0]*2.45,.12)')
Path('solution/restore.inc').write_text('''        def recover_run(power,lead,spectra):
'''+textwrap.indent(s,'    ')+'''
        runs = np.array_split(power,3) if len(power)>=24 else [power]
        return np.concatenate([recover_run(block,lead,spectra) for block in runs])
''')
