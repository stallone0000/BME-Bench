from pathlib import Path
import re
t=next(Path('../../../tasks').glob('bme-147-*'))
p=t/'environment/CONTRACT.md'
v=t/'tests/evaluate_hidden.py'
e=Path('../dev-eval/evaluate_suite.py')
pooled=dict(vgrf_mae_bw=3.36,grf_3d_mae_bw=2.0,cop_2d_mae_cm=1.90,ik_rms_deg=1.81,moment_10dof_mae_bwht=.481,kam_peak_err_bwht=.425,pelvis_res_force_n=3.0,pelvis_res_moment_nm=.525,jcf_mean_mae_bw=.30,mcf_mae_bw=.224,mcf_peak_err_bw=.33)
worst=dict(vgrf_mae_bw=6.1,cop_2d_mae_cm=3.35,moment_10dof_mae_bwht=.74,kam_peak_err_bwht=1.55,pelvis_res_force_n=8.,pelvis_res_moment_nm=3.2,jcf_mean_mae_bw=.45,mcf_mae_bw=.39,mcf_peak_err_bw=1.35)
s=p.read_text().replace(r'\left|',r'\left\vert ').replace(r'\right|',r'\right\vert ')
for k,val in pooled.items():
 i=s.index(' | `'+k+'`',s.index('### 6.2'))
 j=s.index('\n',i)
 cells=s[i:j].split(' | ')
 cells[2]=fr'$\le {val}$'
 if k in worst: cells[3]=fr'$\le {worst[k]}$ |'
 s=s[:i]+' | '.join(cells)+s[j:]
p.write_text(s)
for script,key1,key2 in [(v,"POOLED_CEILINGS =","WORST_CASE_CEILINGS ="),(e,'"pooled": {','"worst_regime": {')]:
 s=script.read_text()
 for d,key in [(pooled,key1),(worst,key2)]:
  for k,val in d.items():
   if key==key2 and '"'+k+'": ' not in s[s.index(key):s.index('}',s.index(key))]:
    i=s.index(key)+len(key)
    i=s.index('\n',i)+1
    s=s[:i]+('    ' if script==v else '        ')+f'"{k}": {val},\n'+s[i:]
   start=s.index('"'+k+'": ',s.index(key))+len(k)+4
   end=s.index(',',start)
   float(s[start:end])
   s=s[:start]+str(val)+s[end:]
 script.write_text(s)
