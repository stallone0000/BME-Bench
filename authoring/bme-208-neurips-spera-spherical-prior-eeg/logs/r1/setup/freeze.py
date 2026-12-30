from pathlib import Path
a=Path(__file__).resolve().parent
d=a.parents[1]/'tasks'/a.name
p=d/'tests/verify.py'
s=p.read_text()
limits = {
    'mobile':   [.515, .337, .193, .892, .454, .704],
    'frontal':  [.649, .415, .201, 1.003, .505, .763],
    'sparse':   [.559, .371, .218, .929, .456, .628],
    'traction': [.529, .343, .195, .900, .392, .737],
    'pooled':   [.546, .357, .195, .905, .440, .691],
}
table='| Population | Voltage | Latent | Relation | Power | Clock | Contact |\n|---|---:|---:|---:|---:|---:|---:|\n'
code='LIMITS = {\n'
for key,row in limits.items():
    table+='| '+key+' | '+' | '.join(f'{x:.3f}' for x in row)+' |\n'
    code+=f'    "{key}": {row},\n'
s=s[:s.index('LIMITS =')] + code+'}\n\n\n'+s[s.index('def sha256_bytes'):]
s=s.replace('PER_GROUP = 40','PER_GROUP = 64').replace('SEED = 471938','SEED = 720328')
s=s.replace('        frames.append(wave.copy())','''        if not frames:
            reject = np.eye(len(G)) - G @ np.linalg.pinv(G)
        if np.max(np.abs(reject @ wave)) > 2e-4:
            raise ValueError("signal outside the neural field space")
        frames.append(wave.copy())''')
s=s.replace('    torch.set_num_threads(1)','    # Small CPU tensor operations. Keep the second core available for the worker.\n    torch.set_num_threads(1)')
p.write_text(s)
p=d/'environment/CONTRACT.md'
p.write_text(p.read_text().split('| Population |')[0]+table)
