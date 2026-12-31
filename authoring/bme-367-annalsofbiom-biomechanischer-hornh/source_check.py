from pathlib import Path
import re
a=Path(__file__).resolve().parent
src=a/'upstream-repo'
dst=a.parents[1]/'tasks'/a.name/'environment'
def part(name,*ranges):
    s=(src/name).read_text().splitlines()
    return '\n'.join('\n'.join(s[i-1:j]) for i,j in ranges)+'\n'
def compare(name,s):
    s=re.sub(r'//[^\n]*','',s).replace('hornhautzwilling/','bench/')
    s=re.sub(r', Frigelli 2026|, wie bei Frigelli 2026','',s)
    s=re.sub(r'\s*Plan\s+\*Plan\s*\n','\n',s)
    s=re.sub(r'\n[ \t]*\n(?:[ \t]*\n)*','\n\n',s)
    if name=='cornea/config.go':
        s=s.replace('import "math"','')
    actual=(dst/name).read_text().split('// Identify is')[0]
    actual=re.sub(r'//[^\n]*','',actual)
    assert ''.join(s.split())==''.join(actual.split()),name
    print('PASS',name)
for f in ('shell','visc','newton'):
    name=f'fem/{f}.go'
    compare(name,(src/name).read_text())
s=part('cornea/config.go',(5,14),(22,23),(27,67),(114,120),(372,377))
s=s[:s.index('type Config')]+'''type Config struct {
 Eye Eye
 Keratoconus Keratoconus
 Edema Edema
 Numerics Numerics
 Graft Graft
}
'''+s[s.index('type Eye'):]
s=s.replace('type Numerics','}\ntype Numerics')
compare('cornea/config.go',s)
compare('cornea/build.go',part('cornea/build.go',(4,267),(287,496),(591,595)))
s=part('sim/ni.go',(4,106))
s=s[:s.index('// NIResult')] if '// NIResult' in s else s[:s.index('type NIResult')]
s+=part('sim/ni.go',(113,128)).split('// NIAt')[0]
compare('sim/ni.go',s)
