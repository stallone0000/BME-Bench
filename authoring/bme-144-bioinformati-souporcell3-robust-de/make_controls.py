from pathlib import Path
base=Path(__file__).resolve().parent
root=base.parents[1]/'tasks'/base.name
# Freeze both comparison methods at the anchor-only repair.
source=base/'repair-results'/'pilot'
controls=base/'a-controls'
for name in ('strong_competent_baseline','decoupled_or_static'):
    dest=controls/name
    for filename in ('cluster.py','solve.sh'):
        (dest/filename).write_bytes((source/filename).read_bytes())
    text=(source/'consensus.py').read_text()
    if name=='strong_competent_baseline':
        # Ordinary soft EM: update from all rows and classify under the fitted posterior.
        start=text.index('    def exclude')
        end=text.index('    def single_scores')
        text=text[:start]+text[end:]
        text=text.replace('        cavity = exclude()\n','')
        start=text.index('            own =')
        end=text.index('        return scores')
        text=text[:start]+text[end:]
        start=text.index('                same =')
        end=text.index('                pred =')
        text=text[:start]+text[end:]
        text=text.replace('    sing,both = classify()\n    update(sing)','    for _ in range(2):\n        sing,both = classify()\n        update(sing)')
    else:
        # Transfer-only classification using the incoming panel and HWE.
        text=text[:text.index('    def update')] + text[text.index('    i,j = np.triu_indices'):]
        text=text.replace('    sing,both = classify()\n    update(sing)\n','')
    (dest/'consensus.py').write_text(text)
