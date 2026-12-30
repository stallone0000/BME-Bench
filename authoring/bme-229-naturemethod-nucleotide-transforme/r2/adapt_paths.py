from pathlib import Path
import re
t=Path('../../../tasks')/Path.cwd().parent.name
orig=Path('../../../easy-pool')/(t.name+'__round-1')
def get(name):return (orig/name).read_text()
def put(name,s):(t/name).write_text(s)
