from pathlib import Path
p=Path('CONTRACT.md')
s=p.read_text().split('## 5.')[0]
s=s[:s.index('# Single')]+'''# Single-cell lineage reconstruction and serial plasma monitoring

## 1. Scope

The tumour reference is a rooted binary singlet lineage tree with one genotype column per droplet. The native search, read-count pipeline and serial monitor form one system. All programs run offline from `/workspace`. Only the supplied inputs and the current and past observations may inform outputs. Do not inspect evaluation code or processes, infer answers from filenames or identifiers, use precomputed case answers, or modify the evaluator. All three programs must exit successfully on valid inputs.

'''+s[s.index('## 2.'):]
s=s.replace('Must print:', 'For search modes print the following fields. The initial-tree mode has its own output below.').replace('accurate to at least `1e-2` of exact evaluation','see certificate tolerance below')
s=s.replace('in `-v` mode).','in `-v` mode, with either the supplied names or 1-based indices).')
s=s.replace('(`g_c in {0, 1}`).','(`g_c in {0, 1}`). A colon after the index and non-Site header lines are allowed. Site rows may appear in any order, exactly once each.')
s=s.replace('the exact infinite-sites', 'the exact infinite-sites')
s=s.replace('### 4.3 Output Artifacts', '''Identifiers are nonempty Newick-safe alphanumeric or underscore strings. Site and cell order are arbitrary. A zero total means no information. The reference data include coalescent, outgroup, rare-subclone and highly unbalanced trees. Each proper internal clade carries at least one marker in the read-count cohorts. The direct probability matrices have no such guarantee.

For the single-cell observation model, given depth N and error e, alternate counts are binomial with probability e + (1−2e)q. Wild type has q=0. A heterozygote has q=0 or 1 with probability δ/2 each. Otherwise q is drawn from Beta(ρμ,ρ(1−μ)), with μ=0.5 or the skewed balance, approaching fixed μ at high concentration. Doublets start with the sum of the two binary genotypes as alternate copy count among four. Each chromosome drops independently with probability min(0.45,δ/2), conditional on at least one surviving. The surviving fraction sets the beta mean, with endpoints fixed. Error, amplification and dropout parameters in this stage are unknown.

### 4.3 Output Artifacts''')
p.write_text(s)
