from collections import Counter


def signatures(annotation):
    items = annotation['entities']
    inbound = {i: [] for i in items}
    for child in items.values():
        for kind, target in child['relations']:
            inbound[target].append((child['label'], child['tokens'].lower(), kind))
    return Counter((v['label'], v['tokens'].lower(), tuple(sorted(inbound[i])))
                   for i, v in items.items() if not v['relations'])


def weight(unit):
    return 10 if unit[0]=='MEAS' or any(e[0]=='MEAS' for e in unit[2]) else 1


def audit(hyp, ref):
    a, b = signatures(hyp), signatures(ref)
    return [sum(weight(u)*n for u,n in bag.items()) for bag in (a&b,a,b)]
