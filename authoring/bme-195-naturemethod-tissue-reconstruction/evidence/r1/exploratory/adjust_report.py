from pathlib import Path
p=Path('report.py')
s=p.read_text()
s=s[:s.index('def maxima(')]+'''def ceiling(d,n):
    by_id = {c['id']:c['details']['ceiling'] for c in d['cases'] if c['id'].startswith(n+'/')}
    return [by_id[n+'/'+m] for m in d['metrics']]

def binding(d):
    values,ceilings=[],[]
    for j in range(5):
        n=max((n for n in d['regimes'] if n!='pooled'),
              key=lambda n:d['regimes'][n][j]/ceiling(d,n)[j])
        values.append(d['regimes'][n][j])
        ceilings.append(ceiling(d,n)[j])
    return values,ceilings

'''+s[s.index('def row('):]
s=s.replace("in slack(v,worst)","in slack(v,ceiling(d,n))").replace("in zip(v,worst,runs[k]['metrics'])","in zip(v,ceiling(runs[k],n),runs[k]['metrics'])")
s=s.replace("Worst means the maximum of the six regime means for that metric.", "For each metric the binding regime has the largest ratio of regime mean to its applicable ceiling. The standard recoil ceiling is 0.01164. When the standard deviation of recoil per axis exceeds 1.5 first-pass exposure widths the ceiling is 0.01252. Only the long-recoil regime meets that condition. The original errors enter the pool unchanged.")
s=s.replace("    summary+=['| '+label+' ceiling | '+vec(limit)+' |']","    if label=='pooled': summary+=['| pooled ceiling | '+vec(limit)+' |']")
s=s.replace("        summary.append(row(k+' '+label,d['regimes']['pooled'] if label=='pooled' else maxima(d),limit))","""        values,cap=(d['regimes']['pooled'],pool) if label=='pooled' else binding(d)
        if label=='worst': summary.append('| '+k+' binding ceiling | '+vec(cap)+' |')
        summary.append(row(k+' '+label,values,cap))""")
s=s.replace("0.00621 in all six","0.00615 in all six")
p.write_text(s)
