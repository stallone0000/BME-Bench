exec(open('/audit/pilot.py').read().split('for seed in map')[0])
for k,name in enumerate(PROTOCOLS):
    s=Study(name,9012+k)
    ref=atlas=s.atlas
    for stage in range(3):
        f=s.field(stage,atlas)
        out=truth(f)
        tar=truth(s.field(stage,ref),2)
        print(9012,name,stage,*['%.6g'%x for x in errors(s,out,tar,~f.acquired)],round(time.monotonic()-t,2),flush=True)
        atlas=s.next_atlas(*out[1:])
        ref=s.next_atlas(*tar[1:])
