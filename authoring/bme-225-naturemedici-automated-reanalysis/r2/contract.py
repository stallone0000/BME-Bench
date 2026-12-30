from pathlib import Path
base=Path(__file__).resolve().parents[3]
name=Path(__file__).resolve().parents[1].name
src=base/'easy-pool'/(name+'__round-1')/'environment'/'CONTRACT.md'
task=base/'tasks'/name
s=src.read_text().replace('and annotation once per snapshot.', 'and annotation once per snapshot. Preserve the FamilyCheck calls on the indexed pairs.').replace('Its response per family is `[events, origin, scores, orders]`.','Its response per family is `[events, origin, scores, orders]` for routine cases. Cases with a `focus` array use `[events, origin, scores, orders, law]`.').replace('including imports and audits,','including imports and batch audits,').replace('Each process is limited','Each batch has a 180 second deadline. Each process is limited')
s=s.replace('## Evidence updates','''## Multiplexed family counts

A case can have an additional sequencing panel. Either all sites have a `rack` field or none do. At site i it is `[reset, qc, channels]`. The three channel labels on this panel are uncertain. An unobserved assignment maps the three channels, in order, to one of MFS, MSF, FMS, FSM, SMF, SFM. This is the order of the six entries in qc. M, F and S mean mother, father and sibling.

* The assignment at site 0 is uniform. Ignore its reset. Before each subsequent site, retain the previous assignment with probability 1−reset. Otherwise draw uniformly from all six, including the previous assignment. Reset is in [0,1]. The process follows site index, including targets with zero depth. It is independent of pedigree and molecule states a priori.
* The six positive finite qc values are proportional to the likelihoods of the local barcode quality observation under those assignments. The proportionality constant is common to the six entries at that site. These observations are independent across sites given the assignments.
* Each of the three entries in channels is a separate [depth, ALT count] with depth 0–250 and count in [0,depth]. Given assignment and genotypes the trials are independent with the same carrier bias and noncarrier error as for reads. Each sample occurs exactly once at a site. Ordinary reads, confirmations and molecule labels are always correctly identified. They are unaffected by the rack assignment. The panel stays fixed across reviews. Condition on the entire current panel, including the barcode observations, for all molecular probabilities.

## Evidence updates''')
s=s.replace('Return two Python lists `origin, scores`.','Return Python lists `origin, scores` for routine cases and `origin, scores, law` for focus cases.').replace('molecules, confirmations and phase','molecules, rack data when present, confirmations and phase')
s=s.replace('* Every estimate', '''* A present `focus` is a strictly increasing array of 2–6 site indices fixed across waves. The targets have material for linked phase assays. They need not all qualify for review. For K targets, law is the full joint probability vector of length 2^K over their paternal indicators. Entry h corresponds to origin (h >> k) & 1 at focus[k] for each zero-based k. Require sum 1, agreement of each one-site marginal with origin and agreement of each opposite-origin marginal with p whenever that pair is scored. Each equality has absolute tolerance 1e-7. Return this law even with no events.
* Every estimate''')
s=s.replace('each probability must agree','each probability including each law entry must agree')
s=s.replace('dispatch(case, marks, events, pairs, scores)','dispatch(case, marks, events, pairs, scores, law=None)').replace('Unused slots lapse immediately.', 'Unused slots lapse immediately. The driver passes the extra law argument only in focus cases. Prior order lists are binding input even in audits with externally supplied histories. All observations due are already included in the current data.')
s=s.replace('* The priority for an eligible pair','''### Routine cases without focus

* The priority for an eligible pair''')
s=s.replace('## Scoring','''### Linked phase validation in focus cases

These waves have zero or one slot. Each snapshot also gives a phase assay error probability `flip` in [0,0.5). The ticket, eligibility, read return and permanent consumption rules above apply. The following policy replaces the routine priority rule.

* At t let E contain all currently qualifying pairs with an open ticket (latest event at least t−2) and **both** endpoints in focus, including pairs touching already consumed sites. No other pairs can be tested. If no slot or no pair of E has both endpoints free, return []. Otherwise order exactly one such pair.
* The linked assay of i,j ordered at r returns at r+1. It is already included in molecules as an independent P observation with junk 0 and two calls [i,B,0,0] and [j,C,flip,0] using the flip at r. B is fair. B XOR C reports the opposite-origin indicator with that flip probability. It remains listed through later waves. The separate 12-trial read follow-up is still due at r+2.
* Choose the first order by a three-stage projection starting now. This projection is required even on the final wave. Freeze E, today's flip, ticket ages and weights. Each projected stage has one slot. Choose a pair in E with both endpoints still free whenever possible, then permanently consume both. Observe its noisy opposite-origin report before the next choice. Later projected choices may depend on the earlier reports. If no choice remains, no further evidence arrives. Ignore other changes, including pending read returns, within this projection. Only the first order is committed. Each actual wave uses its own newly supplied data.
* The projected origin vector has the submitted law normalized to unit mass. Given this vector, each binary report independently equals the tested pair's opposite-origin indicator with probability 1−flip. For each e in E let p_e be the conditional probability of opposite origins given all projected reports to date. At **each of the three stages**, after any report, charge the sum over all e in E of
  `(t−f_e+1)(1+b_e)(1+q_e) min(3(1−p_e), 2 p_e)`.
  Here f is the ticket start, b the number of current bit-4 endpoints and q the submitted current joint score. Include all pairs of E in this sum even when no free material remains. A zero-probability report history contributes zero.
* Minimize expected total charge over all three stages. For each first order its value uses optimal contingent subsequent choices. Return the lexicographically smallest pair within 1e-8 absolute of the minimum as a singleton list. Use binary64 or more accurate arithmetic. An incorrect dispatch fails and counts as empty in continued diagnostic scoring.

## Scoring''')
s=s.replace('For each wave count','All scored families have focus. For each wave count').replace('Each loss is an arithmetic', '''The Joint loss is the sum over h of (law[h]−1[h is the true focus origin code])², one contribution per family per wave.

Each loss is an arithmetic''').replace('all 25 ceilings','all 30 ceilings')
s=s.replace("### Routine", "\n### Routine").replace("If no slot or no pair of E has both endpoints free","If there is no slot, or if no pair of E has both endpoints free")
import ast
tree=ast.parse((task/'tests/exact_ref.py').read_text())
caps=next(n.value for n in tree.body if isinstance(n,ast.Assign) and n.targets[0].id=='CEILINGS')
rows=eval(compile(ast.Expression(caps),'','eval'))
cols='origin spurious missed segregation review joint'.split()
table='| Cohort | Origin | Spurious | Missed | Segregation | Review | Joint |\n|---|---:|---:|---:|---:|---:|---:|\n'
for k,v in rows.items():
    table+='| '+k+' | '+' | '.join(f'{v[m]:.6f}' for m in cols)+' |\n'
s=s[:s.index('| Cohort |')]+table+'\n'+s[s.index('Reward is'):]
(task/'environment/CONTRACT.md').write_text(s)
