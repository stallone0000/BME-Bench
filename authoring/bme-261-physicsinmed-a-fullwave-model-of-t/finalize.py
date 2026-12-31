from report import *
for old in list(home.glob('locked-*.log')):
    new=old.name[7:]
    if new.startswith(('dev-', '50461873-', '71140153-', '9431824-')):
        new='oracle-'+new
    assert 'reward ' in old.read_text()
    old.rename(home/new)
status=finish(50461873)
for seed in ['dev','50461873','71140153','9431824']:
    d=parse(f'oracle-{seed}-1')
    print(seed, margins(d))
    assert np.all((margins(d)[0]>=15)&(margins(d)[0]<=24))
print(status)
