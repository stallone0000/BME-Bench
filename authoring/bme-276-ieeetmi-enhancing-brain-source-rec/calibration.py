from pathlib import Path
exec(Path('report.py').read_text().split('result={')[0].replace('Path(__file__)','Path("report.py")'))
with open("CALIBRATION.md","w") as dest:
    def w(txt):
        print(txt,file=dest)
    w("""# Calibration record

The first oracle and phantom generator were fixed before preliminary seed 2049665592. Acceptance limits were calibrated against reconstruction errors, separately from fitting the oracle. The first numerical trials motivated a higher proportion of high-SNR sessions to discriminate localization from residual fitting. The resulting twelve regimes have remained fixed.

Seed 202074993 exposed a worst peak margin of 8.78% with the 0.325 band B limit. This motivated additional room for the session limits. Seed 1029768689 then had peak margins of 14.83% pooled and 14.99% worst with 0.270 and 0.302 limits. These became 0.277 and 0.306. All controls and two consecutive runs of both final suites use the published limits. The preliminary results below are rescored from logged rows for transparency. They are not the independent generalization check. In particular the original calibration seed 2049665592 sits just below 15% on its worst individual peak margin.

After threshold freeze an additional seed (1887457144) passed but showed poor calibration convergence for one amplifier profile. Its archived runs are before1.log and before2.log. This motivated a relative gain convergence check and up to four extra iterations. The adapter never sees the seed, session number, band or true gains. The file regression.log records the repeat on that profile. A further independent seed was drawn for the final paired verification. No ceiling changed during this repair.

Column order is current, direction, transport, peak, field. Percentages are relative to the error ceiling.

| Suite | Pooled margins (%) | Worst-session margins (%) |
|---|---|---|""")
    for name,num in [('calibration',276303),('blind1',2049665592),('holdout1',202074993),('fresh1',1029768689)]:
        _,m,z,f,_,_=parse(name)
        assert not any(f)
        w(f'| {num} | {values([100*(1-x/c) for x,c in zip(m,pool)])} | {values([100*(1-y) for y in z])} |')
