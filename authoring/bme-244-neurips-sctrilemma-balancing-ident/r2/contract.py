from pathlib import Path
import sys
p=Path(sys.argv[1])/'environment/CONTRACT.md'
s=p.read_text().replace('# Paired panel recovery','# Single-cell recovery from overlapping lysate pools').replace('All other package files,','The contract, smoke check, all other package files,').replace('submitted. There','submitted. Keep the existing entries in panel/ with no additions except __pycache__. There')
i=s.index('There are no labeled')
j=s.index('| Argument')
s=s[:i]+"""No labeled target cells or pure target libraries are available.

All inputs are NumPy arrays. Each scoring call has B=24 sublibraries (blocks)
of 24 cells and 24 wells each, N=576. A row i indexes both a source cell
and its primary well. These are different objects. Row i of the outputs
refers to the original cell. Row i of counts, track and tracer refers to
the well. Both belong to block[i]. All indices are zero based. Block b
identifies donor b//4, condition (b%4)//2 (0 baseline, 1 challenged) and
sublibrary b%2. The whole cohort is available at once. There is no time
axis or spatial ordering. Each regime rotates six ranks of nominal
lineage abundance across six cohorts. Actual frequencies fluctuate by
donor, condition and sublibrary. Genes are in vocabulary order 0 through
71, including zeros. Never reorder returned rows or genes.

### Physical layout

Every consecutive triple of scored rows (3k, 3k+1, 3k+2) is one group
from a single block. Groups are shuffled together across the cohort.
Let j(i) be the next row cyclically **inside that triple**. Well 0 contains
aliquots of cells 0 and 1, well 1 of cells 1 and 2, well 2 of cells 2 and 0,
and likewise for every triple. There is no mixing across triples except
for the separate ambient background. The unscored interface case has B=4
and N=8, two rows per block. It tests only the interface, invariants and
finite readout. It has no pooling layout or statistical meaning.

"""+s[j:]
s=s.replace('Cell to sublibrary assignment','Source and well to sublibrary assignment')
i=s.index('Program effects are')
j=s.index('### Unrecorded')
s=s[:i]+"""### Source, pooling and capture model

For hidden lineage k and activity vector w, Y is the row normalization
of reference[k] multiplied elementwise by exp(w @ programs[k] + ε).
The three activities have typical magnitude of order one and lie within
±2.3. Gene-specific biological fluctuations ε have log SD about 0.08.
This clean Y, including the fluctuations, is the target.

Cell i has positive RNA yield M_i and sends fraction s_i to well i
and the remaining 1−s_i to the preceding well. Relative log yields
range from −1.2 to 1.2 with lineage and activity dependence and individual
variation (roughly 0.3–0.5 log SD). A hidden flow imbalance shifts the
split log odds jointly across a block, with an additional condition
shift of unknown sign. Typical block and condition effects are 0.3–0.7
log odds each. Individual split variation is about 0.14 log odds and
the realized split is clipped to [0.2,0.8]. For j = j(i) the cellular
share of i in well i is

    r_i = M_i s_i / (M_i s_i + M_j (1−s_j)).

The pre-capture composition in well i is

    (1−f_i) [r_i Y_i + (1−r_i) Y_j] + f_i ambient[block[i]].

Ambient profiles vary around local and cohort mean compositions. The
ambient fraction f_i ranges from 0.015 to 0.60. Capture multiplies this
mixture gene by gene by the exponential of the sum of block log efficiency,
true exposure times axis, and the processing response below. Normalize to
sum one before applying the well's library budget. Exposure has shared and
individual components. Exposure and processing prevalence can correlate
with the primary source's lineage and activities. The track and tracer
readings have independent noise of about 0.32 exposure units and 0.032
fraction units respectively before clipping tracer.

Libraries have independent variable budgets (400–8500 expected molecules
before losses). Individual probe failures can reduce expected counts to
5–25% of their original values. Sampling is negative binomial with variance
μ + μ²/θ for mean μ and gene-dependent θ roughly 40–90, followed by excess
zeros more common at low signal. Zero counts are genuine outcomes. No
exact yield, split, depth, dropout, efficiency or activity labels are given.

"""+s[j:]
s=s.replace('Each cell has a bead lot','Each well has a bead lot').replace('modest per-cell','modest per-well').replace('condition-dependent capture drift','condition-dependent flow and capture drift').replace('uneven processing group prevalence','uneven processing group prevalence with heterogeneous yields')
i=s.index('2. **State**')
j=s.index('4. **Expression**')
s=s[:i]+"""2. **State** protects variation within lineages and between sources sharing
   wells. Let U be E centered by the mean E of each row's hidden lineage
   across the cohort. Separately let V be E centered by the mean E of each
   row's triple. State is sqrt((RMS(U)² + RMS(V)²)/2).
3. **Context** groups wells by (block, hidden bead lot, hidden preservation
   state). For each well i let weak(i) = i if r_i < 0.5, otherwise j(i).
   For every nonempty group G compute both the Euclidean norm of the sum
   of E_i over i in G and the Euclidean norm of the sum of E_weak(i)
   over i in G. Add both norms across all groups and divide by
   2 N sqrt(24). A source that is weaker in two wells contributes twice
   in the second sum.
"""+s[j:]
p.write_text(s)
