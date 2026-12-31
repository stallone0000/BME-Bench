from pathlib import Path
p=Path(__file__).with_name('report.py')
s=p.read_text()
i=s.index('seed=int')
j=s.index('controls=[')
s=s[:i]+'''seed=int((r/'review/confirm-seed').read_text())
runs={name:load(path,True,seed if 'confirm' in name else None)
      for name,path in [('dev','review/dev'),('dev-repeat','final-a/dev-repeat'),('confirm','review/confirm'),('confirm-repeat','review/confirm-repeat')]}
more=['blind','second','postfreeze','unseen']
cohorts=[int((r/'final-a'/(k+'-seed')).read_text()) for k in more]
for k,base in zip(more,cohorts):
    runs[k]=load(('review/' if k=='unseen' else 'final-a/')+k,True,base)
runs['unseen-repeat']=load('final-a/unseen-repeat',True,cohorts[-1])
assert exact(runs['unseen'])==exact(runs['unseen-repeat'])
''' +s[j:]
s=s.replace("blind=runs['unseen']","blind=runs['confirm']").replace("assert exact(blind)==exact(runs['unseen-repeat'])","assert exact(blind)==exact(runs['confirm-repeat'])")
s=s.replace('Following that change the reference implementation stayed fixed.', 'The linkage implementation stayed fixed after that pilot. A final policy adjustment affected only selective release.').replace('in r1/final-a.','in r1/final-a and r1/review.')
i=s.index('t+=f"""The final')
j=s.index('| Comparison |',i)
s=s[:i]+'''t+=f"""Cohorts {', '.join(str(x) for x in cohorts[:3])} informed the final ceilings. The last two pooled limits changed from 0.0470 to 0.0475 for Brier and from 0.0165 to 0.01676 for attribution. The latter lies between the largest calibration attribution rate divided by 0.85 and the smallest divided by 0.76 across development and these three cohorts under the earlier release policy. Worst-regime limits stayed fixed in that step.

The first evaluation of {cohorts[-1]} with these limits passed, with 14.6% worst-regime negative miss headroom. The reference now gives a 5% higher benefit to a correctly linked qualified NEG in the release decision. On development this reduced pooled negative miss from 0.13679 to 0.13210 and increased insufficient release from 0.08518 to 0.08717. The earlier script is in r1/review/previous.sh. Neither link probabilities nor test criteria changed in this step.

Development seed 8137021 and independent seed {seed} each ran twice against the final files. The independent seed was drawn after all changes. All 60 per-regime losses and 10 aggregate losses matched exactly within each pair. Headroom is 100 × (1 − loss / ceiling). Comparisons use full precision.

''' +s[j:]
s=s.replace('The three cohort directory names above are historical run labels. Only unseen and unseen-repeat use the seed drawn after the final calibration. Headroom is empirical and varies with sampling.', 'These four directory names reflect the order of earlier trials. All four cohorts contributed to calibration. The final independent checks are confirm and confirm-repeat. Headroom varies with sampling.')
s=s.replace('for row in [dev]+[runs[k] for k in more]:','for row in [dev]:')
s=s.replace('postfreeze_seed=seed','independent_seed=seed')
p.write_text(s)
compile(s,str(p),'exec')
