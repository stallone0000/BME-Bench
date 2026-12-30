"""Synthetic paired echo findings. No patient text or measurements."""
import random

# paired observations or measurements and their displayed physical units
PANELS = [
    ('left ventricular', 'right ventricular', 'ejection fraction', 'ejection fraction', '%', '%', (31, 68), (33, 62)),
    ('left atrial', 'right atrial', 'volume index', 'volume index', 'mL/m2', 'mL/m2', (19, 58), (20, 52)),
    ('aortic valve', 'pulmonary valve', 'peak gradient', 'peak gradient', 'mmHg', 'mmHg', (5, 65), (3, 31)),
    ('mitral valve', 'tricuspid valve', 'mean gradient', 'mean gradient', 'mmHg', 'mmHg', (2, 15), (1, 10)),
    ('left ventricular', 'right ventricular', 'end diastolic diameter', 'basal diameter', 'mm', 'mm', (36, 70), (26, 56)),
    ('aortic valve', 'mitral valve', 'peak velocity', 'mean gradient', 'cm/s', 'mmHg', (90, 390), (2, 18)),
    ('left atrial', 'right atrial', 'thrombus', 'mass', '', '', None, None),
    ('mitral valve', 'tricuspid valve', 'regurgitation', 'regurgitation', '', '', None, None),
    ('left ventricular', 'right ventricular', 'wall thickening', 'dilatation', '', '', None, None),
    ('aortic valve', 'mitral valve', 'peak gradient', 'regurgitation', 'mmHg', '', (5, 58), None),
    ('left ventricular', 'right ventricular', 'ejection fraction', 'dysfunction', '%', '', (26, 72), None),
    ('left atrial', 'right atrial', 'volume index', 'enlargement', 'mL/m2', '', (22, 57), None),
]
# Field mix, side swaps, numeric changes, boundary confusion, omission,
# attachment ambiguity, preferred mode transition, service cadence.
REGIMES = [
    ("chamber_persistence", [0,1,4,6,8,10,11,10], .23,.15,.24,.20,.49,2.6, [2,2,3,2,2]),
    ("valve_handoff", [2,3,5,7,7,9,9,9], .0,.29,.25,.20,.77,2.3, [3,1,2,3,2]),
    ("assertion_bursts", [6,7,8,9,10,11,0,3], .09,.12,.24,.38,.58,1.6, [1,2,3,3,1]),
    ("mixed_drift", list(range(12))+[9,10,11], .13,.18,.37,.26,.52,2.1, [2,3,1,2,3]),
]


def stream(seed, regime, rep):
    rng = random.Random(seed + 100003 * regime + rep * 1337)
    _, panels, flip, noise, trim, omit, attach, persist, cadence = REGIMES[regime]
    phase = rng.randrange(5)
    for wave in range(4):
        def link(step):
            shift = [0,1,int(step%5==0),int(wave in (1,3))][regime]
            return [[rng.uniform(-.55,.55) + (persist if (x+shift)%3==y else 0)
                     for y in range(3)] for x in range(3)]
        doc = dict(initial=[rng.uniform(-1.1,1.1) for _ in range(3)],
                   bridge=link(0), links=[link(i) for i in range(1,5)],
                   pressure=[-2.6,1.1,2.5], escalation=[4.,-.5,-3.],
                   service=[cadence[(phase+i+wave)%5] for i in range(5)], sentences=[])
        if regime==3 and wave>=2:
            doc['pressure']=[-2.0,3.0,.4]
        for j in range(5):
            panel = rng.choice(panels)
            p = PANELS[panel]
            tokens, roots, gold, blocks = [], [], [], []
            def phrase(word):
                i = len(tokens)
                tokens.extend(word.split())
                return [i,len(tokens)-1]
            for h in range(2):
                side, finding, unit, limits = p[h::2]
                if h:
                    phrase('and')
                if limits:
                    cue, lab = rng.choice(['estimated', 'measured', 'calculated']), 'OBS-DP'
                else:
                    cue, lab = rng.choice([('no definite','OBS-DA'),('possible focal','OBS-UC'),
                                            ('evidence of','OBS-DP'),('no','OBS-DA')])
                qual = phrase(cue)
                site = phrase(side)
                root = phrase(finding)
                if panel == 6:
                    root, site = site, root
                site_label = lab if panel == 6 else 'ANAT'
                roots.append([*root, 'ANAT' if panel == 6 else ('MEAS' if limits else lab)])
                site_rel = 'Located_at' if panel == 6 else 'Modify'
                gold.append([*site, site_label, site_rel, h])
                gold.append([*qual, lab, 'Modify', h])
                view = []
                view.append((site, site_label, site_rel, 'site', False))
                view.append((qual, lab, 'Modify', 'context', True))
                if limits:
                    phrase('is')
                    v = rng.randint(*limits)
                    val = phrase(f'{v} {unit.replace("/", " ")}')
                    gold.append([*val,'MEAS','Gauge',h])
                    view.append((val,'MEAS','Gauge','reading', False))
                blocks.extend((h,*b) for b in view)
            reference = ' '.join(tokens)
            # Keep the same token grid in each version.
            for dest,span,label,kind,port,opt in blocks:
                i = span[0]
                if port == 'reading' and rng.random() < noise:
                    tokens[i] = str(max(1,int(tokens[i])+rng.choice([-4,-2,3,5])))
                if port == 'site' and tokens[i] in ('left','right') and rng.random() < flip:
                    tokens[i] = 'right' if tokens[i] == 'left' else 'left'
            groups, optional, ports, attrs = [], [], [], []
            rng.shuffle(blocks)
            for h, span, label, kind, port, opt in blocks:
                group = []
                def option(bounds, tag, rel, target, bias, drift):
                    z = rng.gauss(0,.52)
                    raw = [bias+z+rng.gauss(0,.26)+1.65*drift[m] for m in range(3)]
                    group.append([*bounds,tag,rel,target,raw])
                    attrs.append((h,target,port,drift))
                base = (0.75-2.2*omit) if opt else .45
                option(span,label,kind,h,base,[.32,-.28,-.2])
                if span[1] > span[0]:
                    short = [span[1],span[1]] if port == 'site' else [span[0],span[0]]
                    option(short,label,kind,h,base-1.55+2*trim,[-.32,.58,-.2])
                elif port == 'context':
                    option(span, 'OBS-UC' if label!='OBS-UC' else 'OBS-DP',
                           'Suggestive_of',h,base-1.5,[-.2,.37,-.15])
                if port != 'reading' or p[4] == p[5]:
                    option(span,label,kind,1-h,base-1.38+1.28*attach,[-.38,-.18,.75])
                groups.append(group)
                ports.append(port)
                optional.append(opt)
            # Correlated source and target representations for the pair scoring head.
            feats, mentions = [], []
            for m in range(3):
                def vector(h, port):
                    return [(1-2*h)*rng.uniform(.34,.86), float(port=='site')-.25,
                            float(port=='reading')-.35, rng.gauss(0,.55)]
                f = [vector(i,'reading' if r[2]=='MEAS' else 'site') for i,r in enumerate(roots)]
                f += [vector(h if m!=2 else 1-h,port) for h,t,port,d in attrs]
                feats.append(f)
                mentions.append([[rng.gauss(-.18,.22)] for _ in f])
            doc['sentences'].append(dict(text=' '.join(tokens).replace('mL m2','mL/m2')+'.',
                                         reference=reference.replace('mL m2','mL/m2')+'.',
                                         roots=roots,gold=gold,groups=groups,optional=optional,
                                         ports=ports,features=feats,mentions=mentions))
        yield doc
