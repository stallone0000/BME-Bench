import sys,json
for path in sys.argv[1:]:
    print(path)
    lines=open(path).readlines()
    for line in lines:
        if line.startswith('errors '):
            for row in json.loads(line[7:]):
                print(' '.join('%8.5f'%x for x in row))
        elif not line.startswith('violations'):
            print(line,end='')
