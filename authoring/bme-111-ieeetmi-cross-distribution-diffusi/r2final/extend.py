from pathlib import Path
p=Path('report.py')
s=p.read_text().replace("oracles=['dev1','dev2','fresh1','fresh2']", """blind=int(Path('blind-seed').read_text())
oracles=['dev1','dev2','fresh1','fresh2','blind1','blind2']""").replace('and {seed} for a new draw after solver selection.', ', {seed} for a stress replay and {blind} for a new draw after solver selection.').replace('suite ,','suite,').replace('Dev | Margin | Fresh | Margin | Strong |', 'Dev | Margin | Replay | Margin | Blind | Margin | Strong |').replace('|---|---|---:|---:|---:|---:|---:|---:|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|').replace('        margins.extend([margin(a),margin(b)])','''        h=scores(runs['blind1'],axis)[idx]
        margins.extend([margin(a),margin(b),margin(h)])''').replace("| {c['value']:.10g} |","| {h['value']:.10g} | {margin(h):.3f}% | {c['value']:.10g} |").replace("for run in ('dev1','fresh1','strong_competent_baseline','tv_feedback'):", "for run in ('dev1','fresh1','blind1','strong_competent_baseline','tv_feedback'):").replace('four verifier measurements','six verifier measurements').replace('bash pair.sh fresh for the pairs','bash pair.sh fresh and bash pair.sh blind for the pairs').replace('validation_seed=seed','replay_seed=seed,validation_seed=blind')
p.write_text(s)
p=Path('pair.sh')
p.write_text(p.read_text().replace('for rep in', 'if [[ "$1" = blind ]]; then seed=$(cat blind-seed); fi\nfor rep in'))
p=Path('check.py')
p.write_text(p.read_text().replace("'dev1','fresh1','dev2','fresh2'","'dev1','fresh1','blind1','dev2','fresh2','blind2'").replace("or run.startswith('fresh')","or run.startswith('fresh') or run.startswith('blind')"))
p=Path('head.md')
p.write_text(p.read_text().replace('The validation draw below was generated after freezing this solver.', '''The first stress replay on 675196726 passed the binary score but had only 12.66% worst temporal margin. The final change increases temporal regularization at the last follow-up stage according to the direct signal fraction in the panel model. This is a continuous function of the public memory weights. No limits were changed for this repair. The original measurement is stored under prior-trial. The blind draw was generated after this update.'''))
