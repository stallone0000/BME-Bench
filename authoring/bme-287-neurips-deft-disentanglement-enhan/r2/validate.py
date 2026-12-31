"""Private alternate suite. The only change is the seed passed to the phantom."""
import sys
sys.path.insert(0, '/tests')
import grader
from functools import partial
grader.hp.generate_cohort = partial(grader.hp.generate_cohort,base_seed=int(sys.argv.pop(1)))
grader.main()
