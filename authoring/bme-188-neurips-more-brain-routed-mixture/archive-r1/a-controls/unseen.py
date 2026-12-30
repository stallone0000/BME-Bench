import sys
sys.path.insert(0, '/tests')
import run_verifier
run_verifier.main(base_seed=int(sys.argv[1]))
