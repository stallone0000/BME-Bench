import sys
sys.path.insert(0,'/tests')
import grade
grade.SEED = 367162827
sys.exit(0 if grade.evaluate() else 1)
