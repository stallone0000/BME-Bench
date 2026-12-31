

def trusted():
    modules = {}
    for name,(marker,digest) in LOCK.items():
        data = (WORK/(name+'.py')).read_bytes()
        if marker:
            data, sep, tail = data.partition(marker.encode())
            if not sep:
                raise ValueError('Unimplemented calibration stage: '+name)
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError('Changed fixed kernel: '+name)
        if marker:
            module = types.ModuleType(name)
            exec(compile(data,name+'.py','exec'),module.__dict__)
            modules[name] = module
    return modules['steering'], modules['selectivity']


def evaluate(seed):
    started = time.monotonic()
    st,se = trusted()
    from threadpoolctl import threadpool_limits
    threadpool_limits(1, user_api="blas")
    results = []
    print(*grade.NAMES,flush=True)
    for i in range(len(phantom.FAMILIES)):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cases = []
            for k in range(REPS):
                study, truth = phantom.phantom([seed,i,k],i,st,se)
                cases.append((study['branch'],truth))
                np.savez(folder/f'input{k}.npz',**study)
            subprocess.run([sys.executable,'-B','pipeline.py',tmp],cwd=WORK,check=True)
            scores = []
            for k,(branch,truth) in enumerate(cases):
                path = folder/f'out{k}.npz'
                if path.stat().st_size>65536:
                    raise ValueError('oversized output')
                with np.load(path,allow_pickle=False) as result:
                    scores.append(grade.grade(truth,result,branch,st,se))
            results.append(np.mean(scores,axis=0))
            print(f'family {i:02}', *[f'{x:.10f}' for x in results[-1]],flush=True)
    values = np.array(results)
    pooled = values.mean(0)
    for key,v in [('mean',pooled),('worst',values.max(0))]:
        print(key,*[f'{x:.10f}' for x in v])
    print('time',round(time.monotonic()-started,2),flush=True)
    return bool((pooled<=grade.POOL).all() and (values<=grade.LIMIT).all())


if __name__ == '__main__':
    sys.exit(0 if evaluate(SEED) else 1)
