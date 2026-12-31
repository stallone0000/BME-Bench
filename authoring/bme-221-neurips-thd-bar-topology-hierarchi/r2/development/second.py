from pathlib import Path
import sys
s=Path('r2/pressure/solution/encoder.inc').read_text()
s=s.replace("            eeg=f['eeg'][mask]", "            read_gain=f.get('read_gain',np.ones(len(mask)))[mask], eeg=f['eeg'][mask]")
s=s.replace('def synchronize(model, frame, forecast, rows):','def synchronize(model, frame, forecast, rows, prior, first=None):')
s=s.replace('    prior = .56*model.lanes + .44/21\n    model.lanes = prior\n    unlocked = rows%3 != 0','''    if first is None:
        model.lanes = prior.copy()
        unlocked = rows%3 != 0
        context = frame
    else:
        context = first
        lane = (2*(rows//3) + rows%3 - 1)%30
        unlocked = (rows%3 != 0) & (model.lanes.max(1)[lane]<.96)''')
s=s.replace('        return frame\n    ix', '        return context\n    ix').replace('predict_clean(model,frame,forecast,rows,~unlocked)','predict_clean(model,context,forecast,rows,~unlocked)').replace("aligned = frame['eeg'].copy()", "aligned = context['eeg'].copy()").replace("sd = frame['sigma'].copy()","sd = context['sigma'].copy()").replace('    gain = np.ones(len(rows))','    gain = context.get("read_gain",np.ones(len(rows))).copy()')
s=s.replace('    aligned = synchronize(model,frame,forecast,rows)','''    prior = .56*model.lanes + .44/21
    aligned = synchronize(model,frame,forecast,rows,prior)
    # Revisit ambiguous lanes using the ones with decisive evidence as
    # additional anchors. All likelihoods use the same one-step prior.
    aligned = synchronize(model,frame,forecast,rows,prior,aligned)''')
Path(sys.argv[1]+'/solution/encoder.inc').write_text(s)
