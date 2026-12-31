import sys
sys.path.insert(0,'/tests')
from grade import evaluate
if not evaluate(int(sys.argv[1])):
    raise SystemExit(1)
