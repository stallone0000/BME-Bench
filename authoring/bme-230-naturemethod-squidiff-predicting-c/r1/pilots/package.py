from pathlib import Path
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
s=t/'solution/solve.sh'
base=(a.parents[1]/'easy-pool'/(a.name+'__round-0')/'solution/solve.sh').read_text()
s.write_text(base[:base.index('        # Keep the joint')] + (a/'r1/resolve').read_text()+"''')\nPY\n")
