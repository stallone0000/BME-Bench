from pathlib import Path
import sys
s=Path("report.py").read_text()
s=s.replace("vals=d.get('summary',{}).get('pooled',{})","meta=d.get('summary',{})\n    vals=meta.get('pooled',meta.get('pooled_lower_bound',{}))\n    sign='≥' if 'pooled_lower_bound' in meta else ''").replace("join(format(vals[k],'.6f')","join(sign+format(vals[k],'.6f')")
s=s.replace("assert d['summary']['pooled'] and not d['families']['interface_hard_limits_and_purity']['fail']", """meta=d['summary']
            if 'pooled_lower_bound' in meta:
                assert meta['aborted']=='irreversible_pooled_error' and not meta['mutated'] and not meta['printed']
                assert any(meta['pooled_lower_bound'][k]>v for k,v in limits[0].items())
                assert len(meta['regimes'])+meta['unscored_regimes']==8
                for k,w in meta['pooled_lower_bound'].items():
                    assert abs(sum(r[k] for r in meta['regimes'].values())/8-w)<1e-14
            else:
                assert meta['pooled'] and not d['families']['interface_hard_limits_and_purity']['fail']""")
s=s.replace('The failed regime count excludes hard checks.', 'A ≥ sign marks a pooled lower bound after early rejection. Failed regimes count only completed groups. Checks include only executed comparisons.')
s=s.replace(",'prefix_optimization':'prefix_optimization'",'')
Path("report.py").write_text(s)
