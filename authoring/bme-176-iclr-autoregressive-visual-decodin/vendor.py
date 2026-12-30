from pathlib import Path
a=Path(__file__).resolve().parent
src=a/'upstream-repo/models'
out=a.parents[1]/'tasks'/a.name/'environment/models'
def copy(name, ranges, changes=()):
    lines=(src/(name+'.py')).read_text().splitlines()
    text='\n'.join(s.split('#')[0].rstrip() for i,s in enumerate(lines,1) if any(l<=i<=h for l,h in ranges))
    for old,new in changes: text=text.replace(old,new)
    import re
    (out/(name+'.py')).write_text(re.sub(r'\n{3,}','\n\n',text).strip()+'\n')
copy('quant',[(1,6),(14,42),(107,166),(169,250)])
copy('basic_var',[(1,7),(15,15),(25,999)], [('try: from torch.nn.functional import scaled_dot_product_attention as slow_attn','try: from torch.nn.functional import scaled_dot_product_attention as slow_attn')])
copy('helpers',[(1,3),(39,60)])
copy('var_eeg',[(1,6),(10,10),(14,48),(51,52),(54,58),(61,61),(65,99),(107,126),(195,240)], [(': Tuple[VectorQuantizer2]',''),('vae_local: VQVAE','vae_local'),('quant: VectorQuantizer2','quant'),('nn.Linear(1024,','nn.Linear(8,')])
(out/'__init__.py').touch()
with (out/'var_eeg.py').open('a') as f:
    f.write('''
    # Extension point. Keep this line and all preceding lines unchanged.
    def render(self, condition):
        """Return cumulative contrast maps for a batch of neural conditions."""
        raise NotImplementedError
''')
