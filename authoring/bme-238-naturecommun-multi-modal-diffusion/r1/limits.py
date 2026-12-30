from pathlib import Path
import re
task=Path("tasks/bme-238-naturecommun-multi-modal-diffusion")
axes=[
("rna_response","RNA response","0.0108","0.0179"),
("atac_response","ATAC response","0.0109","0.0182"),
("rna_sensitivity","RNA sensitivity","0.0418","0.0688"),
("atac_sensitivity","ATAC sensitivity","0.0416","0.0686"),
("contrast","Conditional contrast","0.0186","0.0325"),
("assay_error","Assay error","0.00267","0.00456"),
]
f=task/'tests/cohorts.py'
s=f.read_text()
for key,label,a,b in axes:
    s,n=re.subn(f'    "{key}": '+r'\([^\n]+',f'    "{key}": ({a}, {b}),',s)
    assert n==1
f.write_text(s)
f=task/'environment/CONTRACT.md'
s=f.read_text().split('|---|---:|---:|')[0]+'|---|---:|---:|\n'
f.write_text(s+''.join(f'| {label} | {a} | {b} |\n' for key,label,a,b in axes))
