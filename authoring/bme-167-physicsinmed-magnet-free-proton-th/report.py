from pathlib import Path
import sys,runpy,os
base=Path(__file__).resolve().parent
os.chdir(base)
sys.dont_write_bytecode=True
sys.path.insert(0,str(base/'development/r2'))
runpy.run_path('development/r2/report.py',run_name='__main__')
