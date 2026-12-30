def releases(case, marks, partners):
    seen = {}
    result = []
    for t, (round_, masks) in enumerate(zip(case['rounds'], marks)):
        if not round_['green']:
            continue
        strength = [r if m & 4 else 0 for m, (_, r) in zip(masks, round_['ratings'])]
        for i, j in partners:
            a, b = masks[i], masks[j]
            if not a or not b or (a | b) < 2:
                continue
            prev = seen.get((i, j), (0, 0, 0, 0))
            if a & ~prev[0] or b & ~prev[1] or strength[i] > prev[2] or strength[j] > prev[3]:
                result.append([t, i, j])
                seen[i, j] = (a | prev[0], b | prev[1], max(strength[i], prev[2]), max(strength[j], prev[3]))
    return result
