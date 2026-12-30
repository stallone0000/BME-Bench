import sys,re,subprocess,pathlib
s=pathlib.Path(sys.argv[1]).read_text()
def format_body(m):
    code=subprocess.check_output(['uvx','--offline','ruff','format','--line-length','96','-'],input=m[1],text=True)
    return "<<'PY'\n"+code+"PY\n"
s=re.sub(r"<<'PY'\n(.*?)^PY\n",format_body,s,flags=re.S|re.M)
pathlib.Path(sys.argv[2]).write_text(s)
