from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
p=t/'solution/inverse.inc'
s=(a/'cosine-pilot.inc').read_text()
start=s.index('        choice =')
end=s.index('    theta =',start)
s=s[:start]+'''        # Several neighbouring aliases can have high correlation. Compare
        # refined wrapped mixture likelihoods before committing the latch.
        peaks = np.argpartition(match, -10, axis=2)[:, :, -10:]
        fit = model.xy[peaks]
        ray = s['ray']
        pitch = s['pitch']
        for _ in range(4):
            e = residual[:, :, None, :] - fit @ ray.T
            e -= pitch*np.rint(e/pitch)
            core = np.exp(-.5*(e/.048)**2)
            total = core + .085/.915*np.sqrt(2*np.pi)*.048/pitch
            weight = core/total/.048**2
            h = ray.T @ (weight[..., None]*ray) + np.eye(2)*1.e-6
            fit += np.linalg.solve(h, ((weight*e) @ ray)[..., None])[..., 0]
        score = np.log(total).sum(-1)-.5*np.sum(fit**2, axis=-1)
        best = score.reshape(len(index), -1).argmax(1)
        mode, slot = np.divmod(best, peaks.shape[2])
        rows = np.arange(len(index)), mode, slot
        model.detent[index] = mode-3
        lateral[index], info[index] = fit[rows], h[rows]
'''+s[end:]
p.write_text(s)
