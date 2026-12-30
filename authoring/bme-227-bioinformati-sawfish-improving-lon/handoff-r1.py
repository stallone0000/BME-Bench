import hashlib, pathlib, re, ast
a=pathlib.Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
files=sorted(p for p in t.rglob('*') if p.is_file())
for p in files:
    assert not p.is_symlink() and '\0' not in p.read_text()
    assert not re.search(r'github|https?://|doi\b|arxiv|sawfish|shiqilong|hongyisen|spark-7873|/data/|/home/|mirror|btaf136|saunders|pacificbiosciences',p.read_text(),re.I),p
public=[p for p in files if p.relative_to(t).parts[0] not in ('tests','solution')]
assert len(public)==16
contract=(t/'environment/CONTRACT.md').read_text()
src=(t/'tests/verify.py').read_text()
values={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(src).body if isinstance(n,ast.Assign) and n.targets[0].id in ['LIMITS','IMMUTABLE_SHA256','GRAPH_PREFIX_LEN','GRAPH_PREFIX_SHA256']}
for k,row in values['LIMITS'].items():
    assert '| '+str(k)+' | '+' | '.join(f'{x:.5f}' for x in row)+' |' in contract
for f,h in values['IMMUTABLE_SHA256'].items():
    assert digest(t/'environment'/f)==h
prefix=(t/'environment/src/graph.cpp').read_bytes()[:values['GRAPH_PREFIX_LEN']]
assert prefix.endswith(b'// BEGIN EXTENSION\n') and hashlib.sha256(prefix).hexdigest()==values['GRAPH_PREFIX_SHA256']
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff for Round 1

This is one CPU-only ARM64 task in T05_CSB. The solver edits the two methods in the marked graph extension. The contract describes the pedigree, interval and junction observations, physical constraints, required outputs, all acceptance limits and execution bounds. A single three-site fixture checks the interface. It gives no target calls.

The public build context retains the graph component's MIT license and copyright notices. The public files are plain text and contain no paper citation, project URL, private host or user identifier, or shared storage path. The independent review can use the following SHA-256 manifest relative to the task root.

```text
'''+''.join(f'{digest(p)}  {p.relative_to(t)}\n' for p in public)+'```\n')
print('Checked',len(files),'files,',len(public),'public, 20 limits, immutable source and graph prefix hashes')
