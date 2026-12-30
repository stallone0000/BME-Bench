import sys,json
sys.path[:0]=['/tests','/workspace']
import acquisition
# Use the archive's scoring definitions only, without launching a second supervisor.
src=open('/tests/evaluate.py').read().split('def run():')[0]
exec(src)
for i in reversed(range(18,24)):
    s,raw,y,*truth=sample(i)
    signal=acquisition.calibrate(raw,s['network'])
    signal[~s['valid']]=0
    print(json.dumps(dict(index=i,errors=score(s,*truth,*acquisition.reconstruct(signal,s)))))
