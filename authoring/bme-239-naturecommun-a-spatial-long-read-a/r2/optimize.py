from pathlib import Path
p=Path('fast/umi_filtering.py')
s=p.read_text().replace('from caller import lib, Array, profile','from caller import lib, Array\nfrom ctypes import create_string_buffer')
s=s[:s.index('def variants')]+s[s.index('def affinity'):]
s=s.replace('def infer(group, sr, old, starts, calibration):','def infer(group, sr, old, calibration):')
s=s.replace('    for b,score in sorted(scores.items()):','''    packed = b''.join(s+q+bytes([min(37,max(a,0))]) for _,_,(s,q,a) in rows)
    result = (Array*2)()
    keys = create_string_buffer(18)
    args = (Array*5)(0,0,end,offset,sigma)
    for b,score in sorted(scores.items()):''')
s=s[:s.index('        libset = sr[b]')]+'''        libkeys,counts,abundance = sr.get(b, (b'', None, log(1.5)))
        score += .84*abundance
        background += exp(score)
        args[0],args[1] = score,abundance
        previous = b''.join(sorted(u*n for (tag,u),n in old.items() if b==tag))
        if lib.choose(packed,len(rows),b.encode(),libkeys,counts,len(libkeys)//9,
                      previous,len(previous)//9,args,result,keys):
            if result[0] > best:
                best,answer = result[0],(b,keys.raw[:9])
            if result[1] > donor:
                donor,donor_key = result[1],(b,keys.raw[9:])
''' +s[s.index('    # Independent latent'):]
s=s.replace('        calibration = fit_offset', '''        for b,libset in sr.items():
            umis = sorted(libset)
            obs = [x for u in umis for x in (libset[u],starts.get((b,u),-1))]
            sr[b] = b''.join(umis),(Array*len(obs))(*obs),log(len(libset)+1.5)
        calibration = fit_offset''').replace('infer(group,sr,old,starts,calibration)','infer(group,sr,old,calibration)')
p.write_text(s)
