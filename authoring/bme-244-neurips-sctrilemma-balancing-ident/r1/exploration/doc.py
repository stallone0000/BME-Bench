from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[2]/'tasks'/here.parent.name
f=root/'environment/CONTRACT.md'
s=(here.parents[2]/'easy-pool'/(here.parent.name+'__round-0')/'environment/CONTRACT.md').read_text()
s=s.replace('Allow for all cohorts and scoring within 600 seconds and 3 GiB total memory.', '''The full verifier Python process (imports, all calls and scoring included)
has a 560 second wall limit inside the 600 second job. Its peak Linux
ru_maxrss divided by 1024 must be at most 3072 MiB. The container has
4096 MiB of memory. Use one process. The four thread settings for OpenBLAS,
OpenMP, MKL and Torch are 2. Leave them unchanged.

The verifier checks the fixed files and method prefix by hash, parses the
module (PanelVAE and intervene must remain last at their respective scopes),
and checks input data, parameter and buffer values, evaluation mode and
parameter gradient flags across calls. One extra unscored boundary call at
the tiny shape includes zeros in both controls and both tracer endpoints.
The first scored call is repeated at the end. Absolute elementwise
differences in both outputs must be at most 1e-5. All output constraints
apply to boundary and repeat calls too.''')
s=s.replace('cell-specific exposure along the supplied log-efficiency axis. Exposure','''cell-specific exposure along the supplied log-efficiency axis, plus the
unrecorded processing effects below. Exposure''')
i=s.index('## Return contract')
s=s[:i]+'''### Unrecorded processing effects

Each cell has a bead lot and an RNA preservation state, each binary.
The four joint states recur throughout the cohort. Proportions vary with
block, condition, lineage and activity. A particular block may lack a state.
The log capture response includes a signed gene profile for each factor
and a profile for their interaction. Main effects reverse sign between
levels, with modest per-cell amplitude variation. The interaction changes
sign when either level alone changes. Each main profile has a cohort
component, a shift between conditions and a specimen-specific deviation
shared by both sublibraries of that donor and condition. The interaction
profile is shared across the cohort. These log effects add to the block
and exposure terms on the entire ambient-cell mixture before library
normalization. Neither control table contains the unrecorded responses.
The clean target excludes all capture effects.

Across the panel the common main effects typically have log SD 0.5–0.8,
specimen deviations about 0.4, condition deviations about 0.2–0.35 and
interactions about 0.1–0.25. Some genes with strong responses also mark
lineage. Unknown profiles, frequencies, noise levels and biological shifts
vary across cohorts. No technical group predictions or IDs are requested.
The six evaluation regimes stress lot variation, condition drift,
ambient contamination, uneven group prevalence, dropout and combined
overdispersion with processing shifts. No regime identifier is supplied.

'''+s[i:]
s=s.replace('3. **Context** is RMS of the B × 24 matrix of block means of E. This penalizes\n   technical displacement relative to the actual biology in each block.','''3. **Context** groups cells by (block, hidden bead lot, hidden preservation
   state). Replace each row of E by its group mean and take RMS of this
   N × 24 matrix. This weights groups by cell count and omits empty groups.''')
s=s.replace('4. **Expression** is the square root of the sum over cells and genes of\n   (sqrt(Q_ig) − sqrt(Y_ig))² divided by (2N), with division inside the outer root.', '''4. **Expression** measures both decoded accuracy and agreement with the
   submitted composition. Define L(X) = sum over all cells and genes of
   (sqrt(Q_ig) − sqrt(X_ig))². The score is sqrt((L(Y) + 3 L(P)) / (8N)).
   Use the original returned P converted to float64 for L(P).''')
s=s.replace('Each of 12 regimes is the arithmetic mean of its three independently sampled','Each of six regimes is the arithmetic mean of its seven independently sampled').replace('of the 12','of the six')
f.write_text(s)
