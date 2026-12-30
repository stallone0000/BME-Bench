from pathlib import Path
a=Path(__file__).parent
s=(a/'phantom2.py').read_text()
s=s.replace('K, P, L = 9, 4, 20','K, P, L = 9, 4, 16\n    M -= 3\n    pop *= .28')
s=s.replace('sigma = .52*noise', 'sigma = .85*noise')
s=s.replace('    for b in range(B):','    labels = np.full((B, 2), C)\n    for b in range(B):',1)
s=s.replace('seg[rng.choice(contacts)] += a','labels[b, 1] = rng.choice(contacts)\n            seg[labels[b, 1]] += a')
s=s.replace('gap = 6','gap = 7').replace('        y[b, cut:, :L-gap]', '        labels[b, 0] = delay\n        y[b, cut:, :L-gap]')
s=s.replace('return record, G, clean','return record, G, clean, labels')
Path('tests/phantom.py').write_text(s)
s=(a/'inference2.py').read_text()
s=s.replace('    return offset, contact','''    from scipy.special import softmax
    mass = softmax(joint.reshape(B, -1), axis=1).reshape(joint.shape)
    return offset, contact, mass.sum(1), mass.sum(2)''')
s=s.replace('offset, contact = identify','offset, contact, clock, fault = identify')
s=s.replace('return G @ clean.transpose(2, 1, 0)','return G @ clean.transpose(2, 1, 0), clock, fault')
Path('solution/inference.py').write_text(s)
(a/'a-controls/strong.py').write_text(s.replace('spatial_only=False','spatial_only=True'))
s=(a/'grade2.py').read_text().replace("['voltage', 'slope', 'latent', 'relation', 'power']","['voltage', 'latent', 'relation', 'power', 'clock', 'contact']").replace('np.ones(5)','np.ones(6)')
s=s.replace('    return data','''    probs = []
    for cols in [int(r['gap'][0])+1, len(G)+1]:
        B = len(r['y'])
        prob = np.frombuffer(p.stdout.read(8*B*cols), '<f8').reshape(B, cols)
        assert (prob >= 0).all() and (prob <= 1.000001).all()
        assert np.max(np.abs(prob.sum(1)-1)) <= 1e-6
        probs.append(prob)
    return data, probs''')
s=s.replace('x, samples):','x, labels, prediction):\n    samples, probs = prediction')
s=s.replace('    slope = rel(np.diff(mu), np.diff(x))','''    errors = []
    for prob, label in zip(probs, labels.T):
        errors.append(np.mean(np.sum((prob-np.eye(prob.shape[1])[label])**2, axis=1)))''')
s=s.replace('wave, slope, latent.item(), kl.item(), crps.item()', 'wave, latent.item(), kl.item(), crps.item(), *errors')
s=s.replace('r, G, x = generate','r, G, x, labels = generate').replace('net, r, x, predict','net, r, x, labels, predict')
Path('tests/grade.py').write_text(s)
